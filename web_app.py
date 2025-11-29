# web_app.py - 通用实时语音转录网页版 (Streamlit + WebRTC)
# 启动方式: streamlit run web_app.py
# 适用设备: 电脑、iPad、手机 (需注意 iOS 必须使用 HTTPS 或 localhost)
# 依赖安装(推荐国内源): pip install streamlit streamlit-webrtc av dashscope numpy -i https://pypi.tuna.tsinghua.edu.cn/simple

import streamlit as st
import os
import time
import queue
import struct
import math
import re
import threading

# ----------------- 0. 依赖库智能检查 -----------------
try:
    import av
except ImportError:
    st.error("❌ 缺少依赖库 `av`。请在终端运行：`pip install av -i https://pypi.tuna.tsinghua.edu.cn/simple`")
    st.stop()

try:
    from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration
except ImportError:
    st.error("❌ 缺少依赖库 `streamlit-webrtc`。请在终端运行：`pip install streamlit-webrtc -i https://pypi.tuna.tsinghua.edu.cn/simple`")
    st.stop()

try:
    import dashscope
    from dashscope.audio.asr import Recognition, RecognitionCallback, RecognitionResult
except ImportError:
    st.error("❌ 缺少依赖库 `dashscope`。请在终端运行：`pip install dashscope -i https://pypi.tuna.tsinghua.edu.cn/simple`")
    st.stop()

# ----------------- 1. 配置与初始化 -----------------

st.set_page_config(
    page_title="阿里百炼 - 实时会议转录助手 (Web通用版)",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 样式美化 (基础版 CSS)
st.markdown("""
<style>
    .speaker-tag {
        font-weight: bold;
        padding: 2px 6px;
        border-radius: 4px;
        font-size: 0.9em;
        margin-right: 8px;
    }
    .transcript-line {
        margin-bottom: 8px;
        line-height: 1.6;
        font-size: 16px;
    }
    .stApp {
        background-color: #0e1117;
    }
    /* 隐藏 WebRTC 的视频框 */
    div[data-testid="stVideo"] {
        display: none;
    }
</style>
""", unsafe_allow_html=True)

# ----------------- 2. 核心逻辑类 -----------------

class UIColors:
    COLORS = [
        ("#ffffff", "#444444"), # Spk0
        ("#00e5ff", "#006064"), # Spk1
        ("#e040fb", "#4a148c"), # Spk2
        ("#2979ff", "#0d47a1"), # Spk3
    ]

    @staticmethod
    def get_speaker_style(speaker_id):
        idx = int(speaker_id or 0) % len(UIColors.COLORS)
        fg, bg = UIColors.COLORS[idx]
        return f"color: {fg}; background-color: {bg};"

def calculate_rms(data):
    count = len(data) // 2
    if count == 0: return 0
    try:
        shorts = struct.unpack(f"<{count}h", data)
    except:
        return 0
    sum_squares = sum(s * s for s in shorts)
    return int(math.sqrt(sum_squares / count))

# --- WebRTC 音频处理器 ---
class AudioProcessor:
    api_key = None
    model_name = None
    noise_threshold = 500
    msg_queue = None 

    def __init__(self):
        self.recognizer = None
        self.resampler = av.AudioResampler(format='s16', layout='mono', rate=16000)
        self.initialized = False
        self.phy_silence_start = None
        
        self._current_sentence_id = None
        self._committed_offset = 0
        self._last_text_content = ""
        self._last_text_change_time = time.time()

    def _create_callback(self):
        processor = self
        
        class BridgeCallback(RecognitionCallback):
            def on_open(self): 
                if AudioProcessor.msg_queue:
                    AudioProcessor.msg_queue.put(("status", "✅ 连接建立，正在转录..."))
            
            def on_close(self): pass
            
            def on_error(self, result):
                if AudioProcessor.msg_queue:
                    AudioProcessor.msg_queue.put(("error", str(result)))

            def on_event(self, result):
                if not result.output or not result.output.sentence: return
                
                sentence = result.output.sentence
                text = sentence.get('text', '')
                is_end = str(sentence.get('is_sentence_end', '')).lower() == 'true'
                sid = sentence.get('sentence_id')
                spk_id = sentence.get('speaker_id', 0)
                
                # --- 三层漏斗策略 ---
                current_time = time.time()
                if text != processor._last_text_content:
                    processor._last_text_change_time = current_time
                    processor._last_text_content = text
                
                logic_sil = current_time - processor._last_text_change_time
                
                should_commit = False
                split_idx = -1
                
                if len(text) < processor._committed_offset:
                    processor._committed_offset = 0
                display_text = text[processor._committed_offset:]
                
                if not display_text: return

                # 1. 服务端信号
                if is_end:
                    should_commit = True
                    split_idx = len(text)
                
                # 2. 强标点
                elif not should_commit:
                    match = re.search(r'([。？！])', display_text)
                    if match and len(display_text) > 2:
                        split_idx = processor._committed_offset + match.end()
                        should_commit = True
                
                # 3. 超时
                if not should_commit and logic_sil > 1.2:
                    should_commit = True
                    split_idx = len(text)

                # ID 变化
                if processor._current_sentence_id is not None and sid != processor._current_sentence_id:
                     processor._current_sentence_id = sid
                     processor._committed_offset = 0
                     display_text = text

                if processor._current_sentence_id is None:
                    processor._current_sentence_id = sid

                # 推送数据
                if AudioProcessor.msg_queue:
                    if should_commit:
                        commit_chunk = text[processor._committed_offset:split_idx]
                        processor._committed_offset = split_idx
                        if commit_chunk.strip():
                            AudioProcessor.msg_queue.put(("commit", (spk_id, commit_chunk)))
                        
                        rem = ""
                        if processor._committed_offset < len(text):
                            rem = text[processor._committed_offset:]
                        AudioProcessor.msg_queue.put(("partial", (spk_id, rem)))
                        processor._last_text_change_time = current_time
                    else:
                        AudioProcessor.msg_queue.put(("partial", (spk_id, display_text)))

        return BridgeCallback()

    def recv(self, frame: av.AudioFrame) -> av.AudioFrame:
        if not self.initialized:
            if not AudioProcessor.api_key:
                return frame
                
            dashscope.api_key = AudioProcessor.api_key
            callback = self._create_callback()
            
            self.recognizer = Recognition(
                model=AudioProcessor.model_name,
                format='pcm',
                sample_rate=16000,
                callback=callback,
                enable_turn_detection=True,
                turn_detection_threshold=0.4,
                turn_detection_silence_duration_ms=800,
                disabling_speaker_diarization=False
            )
            try:
                self.recognizer.start()
                self.initialized = True
                print("SDK Started")
            except Exception as e:
                if AudioProcessor.msg_queue:
                    AudioProcessor.msg_queue.put(("error", f"SDK启动失败: {e}"))
                print(f"SDK Error: {e}")

        resampled_frames = self.resampler.resample(frame)
        
        if self.initialized:
            for r_frame in resampled_frames:
                pcm_bytes = r_frame.to_ndarray().tobytes()
                rms = calculate_rms(pcm_bytes)
                if rms < AudioProcessor.noise_threshold:
                    if self.phy_silence_start is None:
                        self.phy_silence_start = time.time()
                    if (time.time() - self.phy_silence_start) > 0.5:
                        try: self.recognizer.send_audio_frame(b'\x00' * len(pcm_bytes))
                        except: pass
                    else:
                        try: self.recognizer.send_audio_frame(pcm_bytes)
                        except: pass
                else:
                    self.phy_silence_start = None
                    try: self.recognizer.send_audio_frame(pcm_bytes)
                    except: pass

        return frame

    def on_ended(self):
        if self.recognizer:
            try: self.recognizer.stop()
            except: pass
        if AudioProcessor.msg_queue:
            AudioProcessor.msg_queue.put(("status", "⏹️ 连接断开"))


# ----------------- 3. 界面逻辑 -----------------

if "msg_queue" not in st.session_state:
    st.session_state.msg_queue = queue.Queue()
if "transcripts" not in st.session_state:
    st.session_state.transcripts = [] 
if "partial_text" not in st.session_state:
    st.session_state.partial_text = None 
if "status_text" not in st.session_state:
    st.session_state.status_text = "等待连接..."

AudioProcessor.msg_queue = st.session_state.msg_queue

# --- 侧边栏设置 ---
with st.sidebar:
    st.title("⚙️ 设置")
    
    # 智能获取 API Key (secrets > env > input)
    default_key = ""
    try:
        default_key = st.secrets.get("DASHSCOPE_API_KEY", "")
    except FileNotFoundError:
        pass
    
    if not default_key:
        default_key = os.getenv("DASHSCOPE_API_KEY", "")
        
    api_key_input = st.text_input("DashScope API Key", value=default_key, type="password")
    
    AudioProcessor.api_key = api_key_input
    
    st.markdown("---")
    
    model_name = st.selectbox(
        "选择模型", 
        ["fun-asr-realtime-2025-11-07", "paraformer-realtime-v2"],
        index=0
    )
    AudioProcessor.model_name = model_name
    
    noise_th = st.slider("噪音过滤阈值", 0, 3000, 500)
    AudioProcessor.noise_threshold = noise_th
    
    st.markdown("---")
    st.info("提示：iPad/iPhone 用户请确保使用 HTTPS 访问，或仅在 Localhost 测试，否则无法调用麦克风。")
    if st.button("🗑️ 清空历史记录", use_container_width=True):
        st.session_state.transcripts = []
        st.session_state.partial_text = None
        st.rerun()

# --- 主界面 ---
st.title("阿里百炼 实时语音转录 (通用版)")
st.caption(f"当前模型: {model_name} | 状态: {st.session_state.status_text}")

# WebRTC 启动器
ctx = webrtc_streamer(
    key="speech-to-text",
    mode=WebRtcMode.SENDONLY, # 只发音频
    audio_receiver_size=1024,
    rtc_configuration=RTCConfiguration(
        {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
    ),
    media_stream_constraints={"video": False, "audio": True},
    audio_processor_factory=AudioProcessor,
)

# --- 显示区域 ---
chat_container = st.container()

with chat_container:
    for spk_id, text in st.session_state.transcripts:
        style = UIColors.get_speaker_style(spk_id)
        st.markdown(
            f"""<div class='transcript-line'>
                <span class='speaker-tag' style='{style}'>Speaker {spk_id}</span>
                <span style='color: #cccccc;'>{text}</span>
            </div>""", 
            unsafe_allow_html=True
        )

partial_placeholder = st.empty()
if st.session_state.partial_text:
    p_spk_id, p_text = st.session_state.partial_text
    style = UIColors.get_speaker_style(p_spk_id)
    partial_placeholder.markdown(
        f"""<div class='transcript-line' style='opacity: 0.7;'>
            <span class='speaker-tag' style='{style}'>Speaker {p_spk_id}</span>
            <span style='color: #f1c40f;'>{p_text}</span>
        </div>""", 
        unsafe_allow_html=True
    )

# --- 后台数据同步循环 ---
if ctx.state.playing:
    try:
        for _ in range(20):
            msg_type, data = st.session_state.msg_queue.get_nowait()
            
            if msg_type == "commit":
                st.session_state.transcripts.append(data)
                st.session_state.partial_text = None
            elif msg_type == "partial":
                st.session_state.partial_text = data
            elif msg_type == "status":
                st.session_state.status_text = data
            elif msg_type == "error":
                st.error(data)
                st.session_state.status_text = "出错"
                
    except queue.Empty:
        pass
    
    time.sleep(0.05)
    st.rerun()