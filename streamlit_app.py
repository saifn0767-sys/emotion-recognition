from collections import deque
import hashlib
import os
import pathlib
from pathlib import Path
import re
import threading
import time
import uuid

import cv2
import joblib
import numpy as np
import streamlit as st
from streamlit_autorefresh import st_autorefresh
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

from dashboard.visualizations import show_dashboard
from database.db import EMOTIONS, initialize_db, is_cloud, log_prediction, read_logs
from vision.feature_extraction import (
    EXPECTED_FEATURES,
    extract_all_features,
    load_predictor,
)

ROOT = Path(__file__).resolve().parent
MODEL_FILE = ROOT / 'models' / 'ck48_final_model.joblib'
PREDICTOR_FILE = ROOT / 'shape_predictor_68_face_landmarks.dat'


st.set_page_config(
    page_title='Facial Emotion Recognition', page_icon='🎭', layout='wide',
    initial_sidebar_state='expanded'
)

APP_CSS = """
<style>
:root {
  --brand: #6c5ce7;
  --brand-2: #00b8a9;
  --ink: #1e2433;
  --muted: #6b7280;
  --card: rgba(255, 255, 255, 0.72);
  --border: rgba(108, 92, 231, 0.16);
}
@media (prefers-color-scheme: dark) {
  :root { --ink: #eef0ff; --muted: #a7adc4; --card: rgba(30, 34, 54, 0.72);
          --border: rgba(150, 140, 255, 0.25); }
}
.stApp {
  background:
    radial-gradient(900px 420px at 85% -10%, rgba(108,92,231,.20), transparent 60%),
    radial-gradient(800px 400px at -10% 10%, rgba(0,184,169,.16), transparent 55%);
}
.block-container { max-width: 1180px; padding-top: 1.2rem; }
img, video, canvas { max-width: 100% !important; height: auto !important;
                     border-radius: 16px; }
[data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
[data-testid="stDataFrame"] { max-width: 100%; overflow-x: auto;
  border: 1px solid var(--border); border-radius: 14px; }

/* Hero header */
.hero {
  background: linear-gradient(120deg, #6c5ce7 0%, #4834d4 55%, #00b8a9 130%);
  color: #fff; border-radius: 22px; padding: 1.6rem 1.8rem 1.35rem;
  box-shadow: 0 14px 34px rgba(72, 52, 212, .28); margin-bottom: 1.1rem;
}
.hero h1 { margin: 0; font-size: 2rem; line-height: 1.2; letter-spacing: .2px; }
.hero p { margin: .45rem 0 0; opacity: .92; font-size: .98rem; }
.hero .chips { margin-top: .85rem; display: flex; flex-wrap: wrap; gap: .45rem; }
.hero .chip { background: rgba(255,255,255,.18); border: 1px solid rgba(255,255,255,.35);
  padding: .22rem .7rem; border-radius: 999px; font-size: .8rem; }

/* Section titles */
.section-title { font-size: 1.35rem; font-weight: 700; color: var(--ink);
  margin: .4rem 0 .2rem; }
.section-sub { color: var(--muted); font-size: .92rem; margin-bottom: .8rem; }

/* Prediction card + probability bars */
.pred-card { background: var(--card); border: 1px solid var(--border);
  border-radius: 18px; padding: 1.1rem 1.2rem; backdrop-filter: blur(6px);
  box-shadow: 0 8px 24px rgba(30, 36, 51, .07); margin-bottom: .9rem; }
.pred-emoji { font-size: 2.6rem; line-height: 1; }
.pred-label { font-size: 1.7rem; font-weight: 800; color: var(--ink);
  text-transform: capitalize; }
.pred-conf { color: var(--muted); font-size: .95rem; }
.prob-row { display: grid; grid-template-columns: 92px 1fr 52px; align-items: center;
  gap: .6rem; margin: .34rem 0; font-size: .9rem; color: var(--ink); }
.prob-name { text-transform: capitalize; }
.prob-track { background: rgba(120, 125, 160, .18); border-radius: 999px;
  height: 12px; overflow: hidden; }
.prob-fill { height: 100%; border-radius: 999px; }
.prob-val { text-align: right; font-variant-numeric: tabular-nums; color: var(--muted); }

/* Metrics, buttons, inputs */
[data-testid="stMetric"] { background: var(--card); border: 1px solid var(--border);
  border-radius: 16px; padding: .85rem 1rem; }
[data-testid="stMetricValue"] { font-weight: 800; }
.stButton > button, [data-testid="stBaseButton"] {
  border-radius: 12px; font-weight: 600; }
[data-testid="stFileUploader"], [data-testid="stCameraInput"] {
  border: 1.5px dashed var(--border); border-radius: 16px; padding: .4rem; }

/* Sidebar */
[data-testid="stSidebar"] { border-right: 1px solid var(--border); }
[data-testid="stSidebar"] [data-testid="stRadio"] label {
  border: 1px solid var(--border); border-radius: 12px;
  padding: .45rem .7rem; margin-bottom: .4rem; background: var(--card); }
.side-note { color: var(--muted); font-size: .82rem; line-height: 1.5; }
.footer-note { color: var(--muted); font-size: .85rem; text-align: center;
  margin-top: 1.4rem; }


/* --- High-quality polish --- */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', system-ui, sans-serif; }
@keyframes fadeUp { from { opacity: 0; transform: translateY(8px); }
                    to { opacity: 1; transform: none; } }
@keyframes heroShift { 0% { background-position: 0% 50%; }
                       50% { background-position: 100% 50%; }
                       100% { background-position: 0% 50%; } }
.hero { background-size: 180% 180%; animation: heroShift 14s ease infinite, fadeUp .5s ease both; }
.pred-card, [data-testid="stMetric"] { animation: fadeUp .45s ease both;
  transition: transform .18s ease, box-shadow .18s ease; }
.pred-card:hover, [data-testid="stMetric"]:hover { transform: translateY(-2px);
  box-shadow: 0 14px 30px rgba(72, 52, 212, .14); }
.prob-fill { transition: width .5s ease; }
[data-testid="stExpander"] { border: 1px solid var(--border) !important;
  border-radius: 16px !important; background: var(--card); }
[data-testid="stExpander"] summary { font-weight: 700; }
.stDownloadButton > button { background: linear-gradient(120deg, #6c5ce7, #00b8a9);
  color: #fff !important; border: none; padding: .55rem 1.2rem;
  box-shadow: 0 8px 20px rgba(72, 52, 212, .25); }
.stDownloadButton > button:hover { filter: brightness(1.07); }
[data-testid="stSlider"] [role="slider"] { background: var(--brand) !important; }
h2, h3 { letter-spacing: .1px; }
.empty-state { border: 1.5px dashed var(--border); border-radius: 18px;
  padding: 1.6rem 1.2rem; text-align: center; color: var(--muted);
  background: var(--card); animation: fadeUp .45s ease both; }
.empty-state .big { font-size: 2.2rem; margin-bottom: .4rem; }
::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-thumb { background: rgba(108,92,231,.35); border-radius: 999px; }

@media (max-width: 768px) {
  .block-container { padding: 0.75rem 0.75rem 2rem 0.75rem; }
  .hero { padding: 1.15rem 1.1rem 1rem; border-radius: 18px; }
  .hero h1 { font-size: 1.45rem; }
  [data-testid="stHorizontalBlock"] > div { flex: 1 1 100% !important; min-width: 0 !important; }
  button, [data-testid="stBaseButton"] { width: 100%; min-height: 44px; }
  [data-testid="stMetric"] { min-width: 0; }
  [data-testid="stRadio"] label { min-height: 44px; }
  .prob-row { grid-template-columns: 78px 1fr 48px; }
}
@media (max-width: 480px) {
  .block-container { padding-left: 0.5rem; padding-right: 0.5rem; }
  .hero h1 { font-size: 1.3rem; }
  .pred-label { font-size: 1.4rem; }
}
</style>
"""


def _inject_css():
  st.markdown(APP_CSS, unsafe_allow_html=True)


_inject_css()


EMOTION_STYLE = {
    'anger': ('😠', '#e55039'),
    'contempt': ('😏', '#8854d0'),
    'disgust': ('🤢', '#20bf6b'),
    'fear': ('😨', '#3867d6'),
    'happy': ('😊', '#f7b731'),
    'sad': ('😢', '#4b7bec'),
    'surprise': ('😲', '#fa8231'),
}


def render_prediction(label, probs, extra_html=''):
  """Prediction card: emoji, label, confidence and coloured probability bars."""
  emoji, color = EMOTION_STYLE.get(label, ('🎭', '#6c5ce7'))
  bars = ''.join(
      '<div class="prob-row"><span class="prob-name">{} {}</span>'
      '<div class="prob-track"><div class="prob-fill" '
      'style="width:{:.1f}%;background:{}"></div></div>'
      '<span class="prob-val">{:.1%}</span></div>'.format(
          EMOTION_STYLE.get(name, ('', '#6c5ce7'))[0],
          name,
          value * 100,
          EMOTION_STYLE.get(name, ('', '#6c5ce7'))[1],
          value,
      )
      for name, value in sorted(probs.items(), key=lambda x: x[1], reverse=True)
  )
  st.markdown(
      '<div class="pred-card">'
      '<div style="display:flex;align-items:center;gap:1rem">'
      f'<div class="pred-emoji">{emoji}</div>'
      f'<div><div class="pred-label" style="color:{color}">{label}</div>'
      f'<div class="pred-conf">Confidence {probs[label]:.1%}{extra_html}</div>'
      '</div></div>'
      f'<div style="margin-top:.8rem">{bars}</div></div>',
      unsafe_allow_html=True,
  )


def section(title, subtitle=''):
  st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
  if subtitle:
    st.markdown(
        f'<div class="section-sub">{subtitle}</div>', unsafe_allow_html=True
    )



def _secret(key):
  try:
    value = st.secrets.get(key)
  except Exception:
    value = None
  return value or os.environ.get(key)

def parse_turn_urls(raw):
  """Accepts a clean comma list or text pasted from the provider

  (e.g. 'urls: "turn:host:80", urls: "turns:host:443?transport=tcp"').
  Keeps only turn:/turns: URLs (STUN is added separately) and removes duplicates.
  """
  found = re.findall(r'turns?:[^\s"\'\,\]\[]+', str(raw or ''))
  return list(dict.fromkeys(found))

def get_rtc_configuration():
  """STUN always. Adds a TURN relay when TURN_URL / TURN_USERNAME / TURN_CREDENTIAL

  are set (Streamlit secrets or env). Set TURN_FORCE_RELAY = true to test that the
  relay really works (all media is then forced through TURN).
  """
  servers = [{'urls': ['stun:stun.l.google.com:19302']}]
  config = {'iceServers': servers}
  urls = parse_turn_urls(_secret('TURN_URL'))
  user, cred = _secret('TURN_USERNAME'), _secret('TURN_CREDENTIAL')
  if urls and user and cred:
    servers.append(
        {'urls': urls, 'username': str(user), 'credential': str(cred)}
    )
    if str(_secret('TURN_FORCE_RELAY')).lower() in ('1', 'true', 'yes'):
      config['iceTransportPolicy'] = 'relay'
  return config

def turn_status():
  urls = parse_turn_urls(_secret('TURN_URL'))
  if urls and _secret('TURN_USERNAME') and _secret('TURN_CREDENTIAL'):
    return f'TURN relay: configured ({len(urls)} URLs)'
  return 'TURN relay: not configured (STUN only)'


@st.cache_resource
def load_assets():
  if not MODEL_FILE.exists():
    raise FileNotFoundError(f'Model missing: {MODEL_FILE}')
  if not PREDICTOR_FILE.exists():
    raise FileNotFoundError(f'Dlib predictor missing: {PREDICTOR_FILE}')
  model = joblib.load(MODEL_FILE)
  n_in = getattr(model, 'n_features_in_', None)
  if n_in is not None and n_in != EXPECTED_FEATURES:
    raise ValueError(
        f'Model expects {n_in} features but the extractor produces'
        f' {EXPECTED_FEATURES}. Use the model trained by the CK+ script.'
    )
  return model, load_predictor(PREDICTOR_FILE)


initialize_db()

# Numeric training labels: 0=anger, 1=contempt, 2=disgust, 3=fear,
# 4=happy, 5=sad, 6=surprise. String labels from older models are
# accepted unchanged, so both model versions work in the app/dashboard.
LABEL_NAMES = {
    0: 'anger',
    1: 'contempt',
    2: 'disgust',
    3: 'fear',
    4: 'happy',
    5: 'sad',
    6: 'surprise',
}


def normalize_label(label):
  """Return the emotion name for a numeric or string model label."""
  if isinstance(label, str):
    text = label.strip().lower()
    if text == 'sadness':
      return 'sad'
    if text.lstrip('-').isdigit():
      return LABEL_NAMES.get(int(text), text)
    return text
  try:
    return LABEL_NAMES.get(int(label), str(label))
  except (TypeError, ValueError):
    return str(label)



# Shared, thread-safe data exchanged between WebRTC frame callback and Streamlit UI.
class SharedState:

  def __init__(self):
    self.lock = threading.Lock()
    self.latest = {
        'label': None,
        'probabilities': {},
        'confidence': None,
        'error': None,
        'face_found': False,
    }
    self.session_id = uuid.uuid4().hex[:10]
    self.last_logged = 0.0
    self.prediction_count = 0


if 'shared_state' not in st.session_state:
  st.session_state.shared_state = SharedState()
state = st.session_state.shared_state


try:
  model, predictor = load_assets()
except Exception as exc:
  st.error(f'Cannot load model assets: {exc}')
  st.info(
      'Place models/ck48_final_model.joblib and'
      ' shape_predictor_68_face_landmarks.dat in the project root as described'
      ' in README.'
  )
  st.stop()

def predict_from_bytes(data):
  """Decode an uploaded/captured photo and classify it. Returns (annotated_rgb, label, probs) or None."""
  image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
  if image is None:
    return None
  features, face, points = extract_all_features(image, predictor)
  if features is None:
    return image[:, :, ::-1], None, {}
  raw_prob = model.predict_proba(features)[0]
  classes = [normalize_label(c) for c in model.classes_]
  probs = {c: float(p) for c, p in zip(classes, raw_prob)}
  label = max(probs, key=probs.get)
  display = image.copy()
  for x, y in points.astype(int):
    cv2.circle(
        display,
        (int(x), int(y)),
        max(1, image.shape[1] // 300),
        (50, 220, 80),
        -1,
    )
  return display[:, :, ::-1], label, probs


class EmotionVideoProcessor(VideoProcessorBase):

  def __init__(self):
    self.last_log_time = 0.0

    # Assets are loaded from Streamlit cached resource in the main thread.
    self.model = model
    self.predictor = predictor
    self.shared = state

    # --- النافذة المنزلقة للتنعيم الزمني (آخر 7 إطارات) ---
    self.window_size = 7
    self.prob_history = deque(maxlen=self.window_size)

  def recv(self, frame):
    image = frame.to_ndarray(format='bgr24')
    display = image.copy()
    try:
      features, face, points = extract_all_features(image, self.predictor)
      if features is None:
        # تفريغ الذاكرة المؤقتة عند اختفاء الوجه لتجنب بقاء نتائج قديمة
        self.prob_history.clear()
        with self.shared.lock:
          self.shared.latest = {
              'label': None,
              'probabilities': {},
              'confidence': None,
              'error': None,
              'face_found': False,
          }
        cv2.putText(
            display,
            'No face detected',
            (18, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (0, 165, 255),
            2,
        )
      else:
        # حساب الاحتمالات الخام للإطار الحالي
        raw_prob = self.model.predict_proba(features)[0]
        classes = [normalize_label(x) for x in self.model.classes_]
        current_probs = {c: float(p) for c, p in zip(classes, raw_prob)}

        # إضافة الاحتمالات الحالية للطابور
        self.prob_history.append(current_probs)

        # --- حساب متوسط الاحتمالات عبر الإطارات الأخيرة (التنعيم) ---
        smoothed_probs = {}
        for c in classes:
          smoothed_probs[c] = float(
              np.mean([hist.get(c, 0.0) for hist in self.prob_history])
          )

        # استخراج التسمية والثقة بناءً على الاحتمالات المنعمة
        label = max(smoothed_probs, key=smoothed_probs.get)
        confidence = float(smoothed_probs[label])

        # رسم المعالم والنص على الإطار
        for x, y in points.astype(int):
          if 0 <= x < display.shape[1] and 0 <= y < display.shape[0]:
            cv2.circle(display, (x, y), 1, (50, 220, 80), -1)

        cv2.putText(
            display,
            f'{label.upper()}  {confidence:.1%}',
            (18, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (30, 220, 90),
            2,
            cv2.LINE_AA,
        )

        with self.shared.lock:
          self.shared.latest = {
              'label': label,
              'probabilities': smoothed_probs,
              'confidence': confidence,
              'error': None,
              'face_found': True,
          }
          self.shared.prediction_count += 1

        now = time.time()
        # تقييد الكتابة في قاعدة البيانات لمرة واحدة كل ثانيتين
        if now - self.last_log_time >= 2.0:
          log_prediction(self.shared.session_id, label, smoothed_probs)
          self.last_log_time = now

    except Exception as exc:
      with self.shared.lock:
        self.shared.latest = {
            'label': None,
            'probabilities': {},
            'confidence': None,
            'error': str(exc),
            'face_found': False,
        }
      cv2.putText(
          display,
          'Processing error',
          (18, 35),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.55,
          (0, 0, 255),
          2,
      )

    return frame.from_ndarray(display, format='bgr24')


st.markdown(
    '<div class="hero"><h1>🎭 Facial Emotion Recognition</h1>'
    '<p>Reading facial expressions with handcrafted features and '
    'multinomial logistic regression — no deep learning.</p>'
    '<div class="chips"><span class="chip">CK+48 dataset</span>'
    '<span class="chip">2,889 features</span>'
    '<span class="chip">7 expressions</span>'
    '<span class="chip">Subject-independent CV</span></div></div>',
    unsafe_allow_html=True,
)
st.sidebar.markdown('## 🎭 Emotion AI')
page = st.sidebar.radio(
    'Navigation',
    ['Photo Capture', 'Live Recognition', 'Analytics Dashboard', 'Stored Data'],
    format_func=lambda name: {
        'Photo Capture': '📸  Photo Capture',
        'Live Recognition': '🎥  Live Recognition',
        'Analytics Dashboard': '📊  Analytics Dashboard',
        'Stored Data': '🗄️  Stored Data',
    }[name],
)
st.sidebar.markdown('---')
st.sidebar.markdown(
    '<div class="side-note">'
    + turn_status()
    + '<br>Storage: '
    + (
        'cloud SQL database'
        if is_cloud()
        else 'local SQLite (set DATABASE_URL for cloud)'
    )
    + '</div>',
    unsafe_allow_html=True,
)

if page == 'Photo Capture':
  section(
      '📸 Photo capture',
      'Take a photo or choose one from your gallery. The image is analysed '
      'in memory and is not saved; only the predicted result is stored.',
  )
  source = st.radio(
      'Source', ['Camera', 'Upload from gallery'], horizontal=True
  )
  shot = (
      st.camera_input('Take a photo')
      if source == 'Camera'
      else st.file_uploader('Choose a photo', type=['jpg', 'jpeg', 'png'])
  )
  if shot is not None:
    data = shot.getvalue()
    result = predict_from_bytes(data)
    if result is None:
      st.error('Could not read this image.')
    else:
      annotated, label, probs = result
      col_img, col_pred = st.columns([1.15, 1], gap='medium')
      with col_img:
        st.image(annotated, use_container_width=True)
      with col_pred:
        if label is None:
          st.warning(
              'No face detected. Face the camera, use good lighting and '
              'try again.'
          )
        else:
          render_prediction(label, probs)
      if label is not None:
        digest = hashlib.md5(data).hexdigest()
        if st.session_state.get('last_photo') != digest:
          log_prediction(f'photo-{state.session_id}', label, probs)
          st.session_state['last_photo'] = digest
        st.caption('✅ Result saved to the SQL database (image not stored).')
  st.markdown(
      '<div class="footer-note">Predicted facial-expression labels are not '
      'direct measurements of a person’s internal emotional state.</div>',
      unsafe_allow_html=True,
  )

elif page == 'Live Recognition':
  section('🎥 Live recognition', 'Real-time expression reading from your camera, smoothed over the last 7 frames.')
  col_video, col_result = st.columns([1.65, 1], gap='medium')
  with col_video:
    webrtc_streamer(
        key='emotion-live-camera',
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=EmotionVideoProcessor,
        media_stream_constraints={
            'video': {
                'width': {'ideal': 480},
                'height': {'ideal': 360},
                'frameRate': {'ideal': 12},
            },
            'audio': False,
        },
        async_processing=True,
        rtc_configuration=get_rtc_configuration(),
    )
  with col_result:
    section('Current prediction')
    st_autorefresh(interval=1200, key='live_metrics_refresh')
    with state.lock:
      latest = dict(state.latest)
      probs = dict(latest.get('probabilities') or {})
      count = state.prediction_count
    if latest.get('error'):
      st.error(latest['error'])
    if latest.get('label') and probs:
      render_prediction(
          latest['label'], probs, extra_html=f' · {count} frames processed'
      )
    elif latest.get('label'):
      st.metric('Predicted expression', latest['label'].upper())
      st.metric('Predicted class probability', f"{latest['confidence']:.1%}")
      st.metric('Frames processed', count)
    else:
      st.markdown(
          '<div class="empty-state"><div class="big">🎥</div>'
          'Start the camera and position your face in view.<br>'
          'Your live prediction will appear here.</div>',
          unsafe_allow_html=True,
      )
  st.markdown(
      '<div class="footer-note">Predicted facial-expression labels are not '
      'direct measurements of a person’s internal emotional state. '
      'Images are not saved by this app.</div>',
      unsafe_allow_html=True,
  )

elif page == 'Analytics Dashboard':
  section('📊 Analytics dashboard', 'Every stored prediction, visualised. Refreshes automatically.')
  st_autorefresh(interval=5000, key='analytics_refresh')
  show_dashboard(read_logs())

else:
  section('🗄️ Stored data', 'SQL table: emotion_log — newest predictions first.')
  logs = read_logs()
  if logs is None or len(logs) == 0:
    st.markdown(
        '<div class="empty-state"><div class="big">🗄️</div>'
        'No predictions stored yet.<br>'
        'Take a photo or start the live camera to collect data.</div>',
        unsafe_allow_html=True,
    )
  else:
    m1, m2, m3 = st.columns(3)
    m1.metric('📝 Total records', f'{len(logs):,}')
    if 'session_id' in logs.columns:
      m2.metric('👥 Sessions', f"{logs['session_id'].nunique():,}")
    if 'dominant_emotion' in logs.columns and len(logs):
      top_emotion = str(logs['dominant_emotion'].mode().iat[0])
      m3.metric(
          '🏆 Most frequent',
          f"{EMOTION_STYLE.get(top_emotion, ('', ''))[0]} {top_emotion.title()}",
      )
    st.dataframe(
        logs,
        use_container_width=True,
        hide_index=True,
        column_config={
            'confidence': st.column_config.ProgressColumn(
                'Confidence', min_value=0.0, max_value=1.0, format='%.1%%'
            ),
        }
        if 'confidence' in logs.columns
        else None,
    )
