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
    page_title='Facial Emotion Recognition', layout='wide',
    initial_sidebar_state='expanded',
)

APP_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', system-ui, sans-serif; }
.stApp {
  background: linear-gradient(150deg, #141033 0%, #2e1a6e 48%, #0a5c66 100%);
  background-attachment: fixed; color: #ffffff;
}
.block-container { max-width: 1220px; padding-top: 1.4rem; }
img, video, canvas { max-width: 100% !important; height: auto !important;
                     border-radius: 14px; }
[data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
[data-testid="stDataFrame"] { max-width: 100%; overflow-x: auto;
  border: 1px solid rgba(255,255,255,.2); border-radius: 14px; }
[data-testid="stMarkdownContainer"], [data-testid="stCaptionContainer"],
label, .stRadio label, .stSelectbox label { color: #ffffff !important; }
[data-testid="stCaptionContainer"] { opacity: .75; }

/* Header */
.eyebrow { font-size: .68rem; font-weight: 800; letter-spacing: 2.2px;
  color: #7ef0d4; }
.app-title { font-size: 1.75rem; font-weight: 800; line-height: 1.15;
  margin-top: .35rem; }
.app-sub { font-size: .85rem; opacity: .8; margin-top: .3rem; }
.chips { display: flex; gap: .45rem; flex-wrap: wrap; margin-top: .8rem; }
.chip { background: rgba(255,255,255,.13); border: 1px solid rgba(255,255,255,.28);
  padding: .28rem .75rem; border-radius: 999px; font-size: .72rem; font-weight: 700; }
.header-rule { border-bottom: 1px solid rgba(255,255,255,.18);
  padding-bottom: 1.1rem; margin-bottom: 1.2rem; }

/* Glass cards and sections */
.glass { background: rgba(255,255,255,.09);
  border: 1px solid rgba(255,255,255,.2); border-radius: 17px;
  padding: 1.15rem 1.25rem; backdrop-filter: blur(8px); }
.section-kicker { font-size: .68rem; font-weight: 800; letter-spacing: 1.8px;
  opacity: .75; }
.section-title { font-size: 1.25rem; font-weight: 800; margin-top: .3rem; }
.section-sub { font-size: .85rem; opacity: .78; line-height: 1.55;
  margin: .35rem 0 .9rem; }

/* Prediction card */
.pred-head { display: flex; justify-content: space-between; align-items: center; }
.badge { font-size: .68rem; background: rgba(126,240,212,.16);
  border: 1px solid rgba(126,240,212,.45); color: #7ef0d4; font-weight: 800;
  padding: .22rem .65rem; border-radius: 999px; }
.pred-main { display: flex; align-items: center; gap: 1rem; margin-top: 1rem; }
.pred-label { font-size: 1.8rem; font-weight: 800; line-height: 1.1;
  text-transform: capitalize; }
.pred-conf { font-size: .78rem; opacity: .8; margin-top: .25rem; }
.prob-list { border-top: 1px solid rgba(255,255,255,.16);
  margin-top: 1rem; padding-top: .8rem; }
.prob-row { display: grid; grid-template-columns: 82px 1fr 48px;
  align-items: center; gap: .6rem; margin: .42rem 0; font-size: .85rem; }
.prob-name { text-transform: capitalize; }
.prob-track { background: rgba(255,255,255,.17); border-radius: 999px;
  height: 8px; overflow: hidden; }
.prob-fill { height: 100%; border-radius: 999px; }
.prob-val { text-align: right; font-variant-numeric: tabular-nums; }
.pred-note { font-size: .78rem; opacity: .75; margin-top: .9rem; }

/* Empty state */
.empty-state { background: rgba(8,6,28,.45);
  border: 1.5px dashed rgba(255,255,255,.32); border-radius: 15px;
  padding: 1.6rem 1rem; text-align: center; }
.empty-state .hint { font-size: .85rem; opacity: .85; margin-top: .6rem; }

/* Widgets on dark glass */
[data-testid="stMetric"] { background: rgba(255,255,255,.09);
  border: 1px solid rgba(255,255,255,.2); border-radius: 15px;
  padding: .85rem 1rem; }
[data-testid="stMetricValue"], [data-testid="stMetricLabel"] {
  color: #ffffff !important; }
.stButton > button, [data-testid="stBaseButton"],
.stDownloadButton > button {
  background: #ffffff !important; color: #241457 !important; border: none;
  border-radius: 11px; font-weight: 800; }
[data-testid="stFileUploader"], [data-testid="stCameraInput"] {
  border: 1.5px dashed rgba(255,255,255,.32); border-radius: 15px;
  padding: .5rem; background: rgba(8,6,28,.35); }
[data-testid="stExpander"] { border: 1px solid rgba(255,255,255,.2) !important;
  border-radius: 15px !important; background: rgba(255,255,255,.07); }
[data-testid="stSidebar"] { background: rgba(16,10,44,.72);
  border-right: 1px solid rgba(255,255,255,.16); }
[data-testid="stSidebar"] [data-testid="stRadio"] label {
  border: 1px solid rgba(255,255,255,.2); border-radius: 11px;
  padding: .55rem .8rem; margin-bottom: .45rem; }
.side-brand { display: flex; align-items: center; gap: .65rem;
  margin-bottom: 1.1rem; }
.side-name { font-weight: 800; letter-spacing: .2px; }
.side-sub { font-size: .62rem; letter-spacing: 1.6px; opacity: .72; }
.side-note { border-top: 1px solid rgba(255,255,255,.16); padding-top: .8rem;
  font-size: .72rem; opacity: .72; line-height: 1.8; }
.video-frame iframe { border: 1px solid rgba(255,255,255,.2);
  border-radius: 17px; background: rgba(8,6,28,.55); }
.status-bar { display: flex; justify-content: space-between; gap: 1rem;
  flex-wrap: wrap; background: rgba(255,255,255,.09);
  border: 1px solid rgba(255,255,255,.2); border-radius: 13px;
  padding: .65rem 1rem; font-size: .78rem; margin-top: .7rem; }
.status-bar .live-dot { color: #ff8a80; font-weight: 800; }
.footer-note { text-align: center; font-size: .78rem; opacity: .66;
  margin-top: 1.3rem; }
::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-thumb { background: rgba(255,255,255,.3);
  border-radius: 999px; }

@media (max-width: 768px) {
  .block-container { padding: 0.85rem 0.8rem 2rem 0.8rem; }
  .app-title { font-size: 1.4rem; }
  [data-testid="stHorizontalBlock"] > div { flex: 1 1 100% !important;
    min-width: 0 !important; }
  button, [data-testid="stBaseButton"] { width: 100%; min-height: 44px; }
  [data-testid="stMetric"] { min-width: 0; }
  [data-testid="stRadio"] label { min-height: 44px; }
  .prob-row { grid-template-columns: 72px 1fr 44px; }
}
@media (max-width: 480px) {
  .block-container { padding-left: 0.55rem; padding-right: 0.55rem; }
  .pred-label { font-size: 1.45rem; }
}
</style>
"""


def _inject_css():
  st.markdown(APP_CSS, unsafe_allow_html=True)


_inject_css()


EMOTION_COLORS = {
    'anger': '#ff7b6e',
    'contempt': '#c4b5fd',
    'disgust': '#4ade80',
    'fear': '#5b8cff',
    'happy': '#ffd166',
    'sad': '#7aa7ff',
    'surprise': '#ff9f6e',
}

FACE_SVG = (
    '<svg width="72" height="88" viewBox="0 0 86 104">'
    '<ellipse cx="43" cy="52" rx="34" ry="44" fill="none" '
    'stroke="rgba(255,255,255,.45)" stroke-width="1.5" '
    'stroke-dasharray="3 4"/>'
    '<g fill="#7ef0d4"><circle cx="28" cy="42" r="2.4"/>'
    '<circle cx="58" cy="42" r="2.4"/><circle cx="43" cy="58" r="2.4"/>'
    '<circle cx="30" cy="74" r="2.4"/><circle cx="43" cy="80" r="2.4"/>'
    '<circle cx="56" cy="74" r="2.4"/><circle cx="20" cy="30" r="2"/>'
    '<circle cx="66" cy="30" r="2"/><circle cx="43" cy="14" r="2"/></g>'
    '<path d="M30 74 Q43 84 56 74" fill="none" stroke="#ffd166" '
    'stroke-width="2.4" stroke-linecap="round"/></svg>'
)


def render_prediction(label, probs, note=''):
  """Formal glass prediction card with a confidence ring and prob. bars."""
  color = EMOTION_COLORS.get(label, '#ffffff')
  circumference = 163.4
  offset = circumference * (1 - probs[label])
  bars = ''.join(
      '<div class="prob-row"><span class="prob-name">{}</span>'
      '<div class="prob-track"><div class="prob-fill" '
      'style="width:{:.1f}%;background:{}"></div></div>'
      '<span class="prob-val">{:.1%}</span></div>'.format(
          name, value * 100, EMOTION_COLORS.get(name, '#ffffff'), value
      )
      for name, value in sorted(probs.items(), key=lambda x: x[1], reverse=True)
  )
  st.markdown(
      '<div class="glass">'
      '<div class="pred-head"><span class="section-kicker">PREDICTION</span>'
      '<span class="badge">Face detected</span></div>'
      '<div class="pred-main">'
      '<svg width="78" height="78" viewBox="0 0 62 62">'
      '<circle cx="31" cy="31" r="26" fill="none" '
      'stroke="rgba(255,255,255,.2)" stroke-width="7"/>'
      f'<circle cx="31" cy="31" r="26" fill="none" stroke="{color}" '
      'stroke-width="7" stroke-linecap="round" '
      f'stroke-dasharray="{circumference}" stroke-dashoffset="{offset:.1f}" '
      'transform="rotate(-90 31 31)"/>'
      f'<text x="31" y="36" text-anchor="middle" fill="#ffffff" '
      f'font-size="14" font-weight="800">{probs[label]:.0%}</text></svg>'
      f'<div><div class="pred-label" style="color:{color}">{label}</div>'
      f'<div class="pred-conf">Predicted class probability '
      f'{probs[label]:.1%}</div></div></div>'
      f'<div class="prob-list">{bars}</div>'
      + (f'<div class="pred-note">{note}</div>' if note else '')
      + '</div>',
      unsafe_allow_html=True,
  )


def section(kicker, title, subtitle=''):
  st.markdown(
      f'<div class="section-kicker">{kicker}</div>'
      f'<div class="section-title">{title}</div>'
      + (f'<div class="section-sub">{subtitle}</div>' if subtitle else ''),
      unsafe_allow_html=True,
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
    '<div class="header-rule">'
    '<div class="eyebrow">UNIVERSITY OF GEZIRA · RESEARCH PROTOTYPE</div>'
    '<div class="app-title">Facial Emotion Recognition</div>'
    '<div class="app-sub">Handcrafted features · Multinomial logistic '
    'regression · No deep learning</div>'
    '<div class="chips"><span class="chip">CK+48</span>'
    '<span class="chip">2,889 features</span>'
    '<span class="chip">7 expressions</span>'
    '<span class="chip">Subject-independent CV</span></div></div>',
    unsafe_allow_html=True,
)
st.sidebar.markdown(
    '<div class="side-brand">'
    '<svg width="34" height="34" viewBox="0 0 24 24" fill="none">'
    '<circle cx="12" cy="12" r="8.5" stroke="#7ef0d4" stroke-width="1.6" '
    'stroke-dasharray="2.5 3"/><circle cx="8.6" cy="10" r="1.3" '
    'fill="#ffffff"/><circle cx="15.4" cy="10" r="1.3" fill="#ffffff"/>'
    '<path d="M8.4 14.6 Q12 17 15.6 14.6" stroke="#ffd166" '
    'stroke-width="1.7" stroke-linecap="round"/></svg>'
    '<div><div class="side-name">Emotion AI</div>'
    '<div class="side-sub">FACIAL ANALYSIS</div></div></div>',
    unsafe_allow_html=True,
)
page = st.sidebar.radio(
    'Navigation',
    ['Photo Capture', 'Live Recognition', 'Analytics Dashboard', 'Stored Data'],
    label_visibility='collapsed',
)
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
      'INPUT',
      'Photo capture',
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
  if shot is None:
    st.markdown(
        '<div class="empty-state">' + FACE_SVG
        + '<div class="hint">Position your face in the frame, then take '
        'or upload a photo.</div></div>',
        unsafe_allow_html=True,
    )
  if shot is not None:
    data = shot.getvalue()
    result = predict_from_bytes(data)
    if result is None:
      st.error('Could not read this image.')
    else:
      annotated, label, probs = result
      col_img, col_pred = st.columns([1.12, 1], gap='medium')
      with col_img:
        st.image(annotated, use_container_width=True)
      with col_pred:
        if label is None:
          st.warning(
              'No face detected. Face the camera, use good lighting and '
              'try again.'
          )
        else:
          render_prediction(
              label,
              probs,
              note='Result saved to the database. The image is not stored.',
          )
      if label is not None:
        digest = hashlib.md5(data).hexdigest()
        if st.session_state.get('last_photo') != digest:
          log_prediction(f'photo-{state.session_id}', label, probs)
          st.session_state['last_photo'] = digest
  st.markdown(
      '<div class="footer-note">Predicted facial-expression labels are not '
      'direct measurements of a person’s internal emotional state.</div>',
      unsafe_allow_html=True,
  )

elif page == 'Live Recognition':
  section('LIVE', 'Live recognition', 'Real-time expression reading, smoothed over the last 7 frames.')
  col_video, col_result = st.columns([1.35, 1], gap='medium')
  with col_video:
    st.markdown('<div class="video-frame">', unsafe_allow_html=True)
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
    st.markdown(
        '</div><div class="status-bar">'
        '<span><span class="live-dot">●</span> Live camera</span>'
        '<span>480 × 360 · 12 fps</span>'
        '<span>Logged once every two seconds</span></div>'
        '<div class="pred-note">Images are not saved by this app.</div>',
        unsafe_allow_html=True,
    )
  with col_result:
    section('OUTPUT', 'Current prediction')
    st_autorefresh(interval=1200, key='live_metrics_refresh')
    with state.lock:
      latest = dict(state.latest)
      probs = dict(latest.get('probabilities') or {})
      count = state.prediction_count
    if latest.get('error'):
      st.error(latest['error'])
    if latest.get('label') and probs:
      render_prediction(
          latest['label'],
          probs,
          note=f'Smoothed over the last 7 frames · {count:,} frames '
          'processed in this session.',
      )
    elif latest.get('label'):
      st.metric('Predicted expression', latest['label'].upper())
      st.metric('Predicted class probability', f"{latest['confidence']:.1%}")
      st.metric('Frames processed', count)
    else:
      st.markdown(
          '<div class="empty-state">' + FACE_SVG
          + '<div class="hint">Start the camera and position your face '
          'in view.<br>Your live prediction will appear here.</div></div>',
          unsafe_allow_html=True,
      )
  st.markdown(
      '<div class="footer-note">Predicted facial-expression labels are not '
      'direct measurements of a person’s internal emotional state.</div>',
      unsafe_allow_html=True,
  )

elif page == 'Analytics Dashboard':
  section('ANALYTICS', 'Analytics dashboard', 'Every stored prediction, visualised. Refreshes automatically.')
  st_autorefresh(interval=5000, key='analytics_refresh')
  show_dashboard(read_logs())

else:
  section(
      'DATABASE',
      'Stored data',
      'SQL table: emotion_log — newest predictions first. Each record '
      'also stores the probabilities of all seven expressions.',
  )
  logs = read_logs()
  if logs is None or len(logs) == 0:
    st.markdown(
        '<div class="empty-state">' + FACE_SVG
        + '<div class="hint">No predictions stored yet.<br>'
        'Take a photo or start the live camera to collect data.</div></div>',
        unsafe_allow_html=True,
    )
  else:
    m1, m2, m3 = st.columns(3)
    m1.metric('Total records', f'{len(logs):,}')
    if 'session_id' in logs.columns:
      m2.metric('Sessions', f"{logs['session_id'].nunique():,}")
    if 'dominant_emotion' in logs.columns:
      m3.metric(
          'Most frequent',
          str(logs['dominant_emotion'].mode().iat[0]).title(),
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
