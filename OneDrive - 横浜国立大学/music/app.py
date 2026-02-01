import streamlit as st
from gradio_client import Client
import time
import numpy as np
import io
import scipy.io.wavfile as wav
import matplotlib.pyplot as plt
import japanize_matplotlib  # 👈 これを追加！

# --- ページ設定 ---
st.set_page_config(page_title="AI Music Composer Pro", page_icon="🎹")

# --- セッションステート初期化 ---
if "history" not in st.session_state:
    st.session_state["history"] = []

st.title("🎹 AI Music Composer Pro")
st.write("Meta社の最新AI『MusicGen』を使って、あなただけのBGMを作ります。")

# --- サイドバー ---
with st.sidebar:
    st.header("🛠 作曲パラメータ")
    user_prompt = st.text_input("イメージ（例: rainy jazz, cyber battle）", "Lo-Fi HipHop")
    base_genre = st.selectbox(
        "ベースの雰囲気",
        ["None (自由入力のみ)", "Chill", "Upbeat", "Rock", "Piano", "Orchestra"]
    )
    duration = st.slider("曲の長さ（秒）", 5, 30, 10)
    st.divider()
    st.info("💡 Tip: 英語で具体的に書くとクオリティが上がります")

# --- メインエリア ---
st.subheader("🎵 新しい曲を作る")
final_prompt = user_prompt
if base_genre != "None (自由入力のみ)":
    final_prompt = f"{user_prompt}, {base_genre} style"
st.write(f"**作曲テーマ:** `{final_prompt}`")

# --- 生成関数 ---
def generate_music(prompt, duration_sec):
    progress = st.progress(0)
    status_text = st.empty()

    try:
        status_text.text("AI MusicGenに接続中...")
        time.sleep(0.5)
        progress.progress(10)

        client = Client("facebook/MusicGen")
        status_text.text("生成中...")
        progress.progress(30)

        result = client.predict(prompt, None, duration_sec, api_name="/predict")
        audio_path = result[0]
        progress.progress(100)
        status_text.success("完成しました！")

        return audio_path, False

    except Exception as e:
        status_text.warning(f"サーバー混雑のため、デモ音源で生成します。（{e}）")
        progress.progress(50)
        time.sleep(0.5)

        sample_rate = 44100
        t = np.linspace(0, duration_sec, int(sample_rate * duration_sec), False)
        freq = 440.0
        if "Rock" in prompt: freq = 110.0
        elif "Piano" in prompt: freq = 523.2
        waveform = np.sin(2*np.pi*freq*t) + 0.5*np.sin(2*np.pi*(freq*1.5)*t)
        waveform_bytes = io.BytesIO()
        wav.write(waveform_bytes, sample_rate, (waveform * 32767).astype(np.int16))
        progress.progress(100)
        status_text.success("完成しました！（デモ音源）")
        return waveform_bytes.getvalue(), True

# --- ボタンで生成 ---
col1, col2 = st.columns(2)
with col1:
    if st.button("作曲する 🚀", type="primary"):
        audio_data, is_dummy = generate_music(final_prompt, duration)
        new_track = {
            "time": time.strftime("%H:%M:%S"),
            "prompt": final_prompt,
            "audio": audio_data,
            "is_dummy": is_dummy
        }
        st.session_state["history"].insert(0, new_track)

with col2:
    if st.button("5秒サンプル再生 🎶"):
        audio_data, is_dummy = generate_music(final_prompt, 5)
        st.audio(audio_data)

# --- 履歴表示 ---
st.divider()
st.subheader("💾 作曲履歴（波形＆ダウンロード可能）")
for i, track in enumerate(st.session_state["history"]):
    with st.expander(f"Track {len(st.session_state['history']) - i}: {track['prompt']}", expanded=(i==0)):
        st.caption(f"作成時刻: {track['time']}")
        if track['is_dummy']:
            st.warning("※デモ音源")
        st.audio(track['audio'])

        # 波形表示
        st.write("📊 波形プレビュー")
        sample_rate = 44100
        if track['is_dummy']:
            audio_array = np.frombuffer(track['audio'], dtype=np.int16)
        else:
            import soundfile as sf
            audio_array, sample_rate = sf.read(track['audio'])
        fig, ax = plt.subplots()
        ax.plot(audio_array[:sample_rate])  # 最初の1秒だけ表示
        ax.set_title("波形（最初の1秒）")
        st.pyplot(fig)

        # ダウンロード
        download_data = track['audio']
        if isinstance(track['audio'], str):
            try:
                with open(track['audio'], "rb") as f:
                    download_data = f.read()
            except:
                pass
        st.download_button(
            label="保存 📥",
            data=download_data,
            file_name=f"music_{len(st.session_state['history']) - i}.wav",
            mime="audio/wav",
            key=f"dl_{i}"
        )
