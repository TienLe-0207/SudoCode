"""Dashboard telesale; dùng lại nguyên luồng UI v2 để giữ các bản freeze có thể kiểm chứng.

    python -m streamlit run ui/dashboard.py --theme.base=light
"""
from pathlib import Path
import hashlib
import os
import runpy
import sys
import tempfile

import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

AUDIO_TYPES = ["wav", "mp3", "m4a", "flac", "ogg", "webm"]


@st.cache_resource(show_spinner=False)
def asr_model():
    """faster-whisper trên CPU (GPU để dành cho Qwen). Đổi model bằng UI_ASR_MODEL, mặc định `small` như số ASR trong báo cáo."""
    from faster_whisper import WhisperModel
    return WhisperModel(os.environ.get("UI_ASR_MODEL") or "small", device="cpu", compute_type="int8")


def transcribe_audio(data, name):
    """Cùng pipeline với asr/transcribe.py: whisper (tên sản phẩm làm initial_prompt) → chuẩn hóa số từng đoạn."""
    from asr.transcribe import load_audio, product_prompt
    from asr.itn import itn
    with tempfile.NamedTemporaryFile(suffix=Path(name).suffix or ".wav", delete=False) as f:
        f.write(data)
        path = f.name
    try:
        segs, info = asr_model().transcribe(load_audio(path), language="vi", beam_size=5, vad_filter=True,
                                            initial_prompt=product_prompt())
        lines = [itn(s.text.strip()) for s in segs if s.text.strip()]
    finally:
        os.unlink(path)
    return lines, round(info.duration, 1)


def audio_input_panel(engine):
    """Nhận lời khách từ file ghi âm hoặc micro: nhận dạng → nhân viên sửa → gửi vào cuộc gọi như lời khách gõ."""
    if engine.sess is None or not engine.calls:
        return
    ss = st.session_state
    n = ss.setdefault("audio_nonce", 0)
    with st.container(key="audio_input", border=True):
        st.subheader("Lời khách từ audio")
        try:
            import faster_whisper  # noqa: F401
        except ImportError:
            st.warning("Chưa cài faster-whisper: `python -m pip install -r requirements-ui.txt` rồi mở lại UI.")
            return
        up_col, mic_col = st.columns(2)
        up = up_col.file_uploader("Tải file ghi âm", type=AUDIO_TYPES, key=f"audio_up_{n}")
        mic = mic_col.audio_input("Hoặc ghi âm trực tiếp", key=f"audio_mic_{n}")
        src = up or mic
        if src is not None and st.button("Nhận dạng giọng nói", key=f"audio_run_{n}"):
            with st.spinner("đang nhận dạng (lần đầu cần tải model)…"):
                try:
                    lines, dur = transcribe_audio(src.getvalue(), getattr(src, "name", "mic.wav"))
                except Exception as exc:
                    st.error(f"Không nhận dạng được audio: {exc}")
                    lines, dur = None, None
            if lines is not None:
                ss[f"audio_text_{n}"] = "\n".join(lines)
                ss["audio_dur"] = dur
        if f"audio_text_{n}" not in ss:
            return
        st.caption(f"Audio {ss.get('audio_dur')} giây. Mỗi dòng là một đoạn nhận dạng; sửa lại cho đúng rồi gửi. "
                   "Nếu audio có cả lời agent, xóa các dòng đó trước khi gửi.")
        text = st.text_area("Lời khách đã nhận dạng", key=f"audio_text_{n}", height=160)
        lines = [x.strip() for x in text.splitlines() if x.strip()]
        b1, b2, b3 = st.columns(3)
        one = b1.button("Gửi thành 1 lượt", type="primary", disabled=not lines, key=f"audio_one_{n}")
        each = b2.button("Gửi mỗi dòng 1 lượt", disabled=not lines, key=f"audio_each_{n}")
        drop = b3.button("Bỏ", key=f"audio_drop_{n}")
        if one or each:
            cur = engine.calls[-1]
            for msg in ([" ".join(lines)] if one else lines):
                eid = hashlib.sha1(f"{cur['session_id']}|{len(cur['turns'])}|{msg}".encode()).hexdigest()[:16]
                with st.spinner("agent đang trả lời…"):
                    engine.say(msg, event_id=eid)
        if one or each or drop:
            ss.pop(f"audio_text_{n}", None)
            ss["audio_nonce"] = n + 1
            st.rerun()


def report_comparison(report, engine):
    """Chỉ trực quan hóa các tỷ lệ đã có trong report; thiếu baseline thì không dựng giá trị thay thế."""
    import altair as alt

    data = []
    order = []
    for title, baseline, system in engine.metric_table(report):
        if not title.endswith("(%)"):
            continue
        title = title.removesuffix(" (%)")
        order.append(title)
        for series, value in (("Hệ thống (full)", system), ("Baseline", baseline)):
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                data.append({"metric": title, "series": series, "value": value})
    if not data:
        return
    series_names = [name for name in ("Hệ thống (full)", "Baseline") if any(row["series"] == name for row in data)]
    with st.container(key="report_comparison", border=True):
        st.subheader("So sánh với baseline")
        st.caption("TSR và CCR cao hơn là tốt hơn. Tỷ lệ hỏi lại và bịa giá, khuyến mãi thấp hơn là tốt hơn. "
                   "Chỉ hiện giá trị có trong báo cáo.")
        chart = alt.Chart(alt.Data(values=data)).mark_bar(cornerRadiusEnd=3, height=12).encode(
            x=alt.X("value:Q", title="Tỷ lệ (%)", scale=alt.Scale(domain=[0, 100])),
            y=alt.Y("metric:N", title=None, sort=order, axis=alt.Axis(labelLimit=260)),
            yOffset=alt.YOffset("series:N", sort=["Hệ thống (full)", "Baseline"]),
            color=alt.Color("series:N", title=None,
                            scale=alt.Scale(domain=series_names, range=["#1760A5", "#A1ADB9"][:len(series_names)])),
            tooltip=[alt.Tooltip("metric:N", title="Chỉ số"), alt.Tooltip("series:N", title="Cấu hình"),
                     alt.Tooltip("value:Q", title="Tỷ lệ (%)", format=".1f")],
        ).properties(height=240).configure(
            font="Segoe UI, system-ui, sans-serif", background="transparent"
        ).configure_view(stroke=None).configure_axis(
            labelColor="#4D5E70", titleColor="#4D5E70", gridColor="#E1E6EC", domain=False,
            labelFontSize=11, titleFontSize=11, labelPadding=10, titlePadding=14, ticks=False,
        ).configure_legend(
            orient="top", labelColor="#253447", labelFontSize=12, symbolType="square", padding=0,
        )
        st.altair_chart(chart, use_container_width=True, theme=None)


st.set_page_config(page_title="SUDO CODE | Bàn làm việc telesale", page_icon="💬", layout="wide",
                   initial_sidebar_state="auto")
st.html("<style>" + (HERE / "assets/dashboard.css").read_text(encoding="utf-8") + "</style>")
with st.container(key="workspace_heading"):
    st.html('''<header class="workspace-heading">
      <h1>Bàn làm việc telesale</h1>
      <p>Tư vấn, theo dõi cuộc gọi và xem lịch sử khách hàng.</p>
    </header>''')

# shortcut: tái dùng script v2 đang khóa hash; khi v2 có hàm render công khai thì gọi trực tiếp.
workspace = runpy.run_path(str(HERE / "app_v2.py"))
with workspace["tab_call"]:
    audio_input_panel(workspace["get_engine"]())
if not workspace["get_engine"]().calls:
    with workspace["tab_call"]:
        st.html('''<section class="call-empty">
          <h2>Chưa có cuộc gọi</h2>
          <p>Chọn số điện thoại và kênh liên hệ trong phần Thiết lập cuộc gọi.</p>
        </section>''')
if "rep" in workspace:
    with workspace["tab_metrics"]:
        report_comparison(workspace["rep"], workspace["E"])
