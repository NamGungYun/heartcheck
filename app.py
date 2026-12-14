import numpy as np
import joblib
import streamlit as st
from PIL import Image
from tensorflow import keras

st.set_page_config(page_title="하트체크 HeartCheck", page_icon="🫀", layout="wide")

NOTICE = "⚠️ 수업용 시제품입니다. 이 결과는 진단이 아닌 참고용이며, 최종 판단은 담당 의사가 합니다."
URGENT = "담당의에게 우선 검토를 요청하세요. 흉통이 계속되면 즉시 응급실로 안내합니다."


# ---------- 모델 불러오기 (처음 한 번만) ----------
@st.cache_resource
def load_models():
    model_heart = keras.models.load_model("model_heart.keras")
    scaler = joblib.load("scaler.pkl")
    model_xray = keras.models.load_model("model_xray.keras")
    return model_heart, scaler, model_xray


model_heart, scaler, model_xray = load_models()


# ---------- 예측 함수 3개 (Colab 셀 2와 같음) ----------
def predict(*values):
    x = scaler.transform(np.array([values], dtype="float32"))
    return float(model_heart.predict(x, verbose=0)[0][0])


def preprocess(img):
    img = img.convert("RGB").resize((96, 96))
    return (np.array(img, dtype="float32") / 255.0)[np.newaxis, ...]


def predict_xray(img):
    p = float(model_xray.predict(preprocess(img), verbose=0)[0][0])
    return {"심비대": p, "정상": 1 - p}


# ---------- 단계 · 색 (기획서 기준: 40% · 60%) ----------
def risk_level(p):
    if p < 0.4:
        return "낮음", st.success
    if p < 0.6:
        return "애매", st.warning
    return "높음", st.error


def xray_level(p):
    if p < 0.4:
        return "정상 가능성 높음", st.success
    if p < 0.6:
        return "판독 보류", st.warning
    return "심비대 의심", st.error


# ---------- 안전장치: 흑백 검사 ----------
def is_grayscale(img, tol=12):
    a = np.array(img.convert("RGB")).astype(int)
    return (np.abs(a[..., 0] - a[..., 1]).mean() < tol
            and np.abs(a[..., 1] - a[..., 2]).mean() < tol)


def pick(label, options):
    # 선택 상자: 화면에는 한글 이름, 모델에는 데이터의 숫자 값
    choice = st.selectbox(label, list(options))
    return options[choice]


# ---------- 화면 ----------
st.title("🫀 하트체크 (HeartCheck)")
st.caption(NOTICE)

with st.sidebar:
    st.header("검사 수치 13개")
    st.caption("숫자칸은 학습 데이터 범위 안에서만 입력됩니다.")
    age = st.number_input("나이 (29~77세)", min_value=29, max_value=77, value=55)
    sex = pick("성별", {"남성": 1, "여성": 0})
    cp = pick("흉통 유형", {"전형적 협심증": 1, "비전형적 협심증": 2,
                         "비협심성 흉통": 3, "증상 없음": 4})
    trestbps = st.number_input("안정 시 혈압 (94~200 mmHg)", min_value=94, max_value=200, value=130)
    chol = st.number_input("콜레스테롤 (126~564 mg/dL)", min_value=126, max_value=564, value=245)
    fbs = pick("공복 혈당 120 mg/dL 초과", {"아니오": 0, "예": 1})
    restecg = pick("안정 시 심전도", {"정상": 0, "ST-T 이상": 1, "좌심실 비대": 2})
    thalach = st.number_input("최대 심박수 (71~202)", min_value=71, max_value=202, value=150)
    exang = pick("운동 유발 협심증", {"아니오": 0, "예": 1})
    oldpeak = st.number_input("ST 하강 (0.0~6.2)", min_value=0.0, max_value=6.2, value=1.0, step=0.1)
    slope = pick("ST 기울기", {"상승": 1, "평탄": 2, "하강": 3})
    ca = pick("주요 혈관 수 (형광투시)", {"0개": 0, "1개": 1, "2개": 2, "3개": 3})
    thal = pick("탈륨 검사 결과", {"정상": 3, "고정 결손": 6, "가역적 결손": 7})
    run = st.button("위험도 계산", type="primary")

tab1, tab2 = st.tabs(["심장질환 위험도 (검사 수치)", "심비대 판독 (흉부 X-ray)"])

with tab1:
    st.caption(NOTICE)
    if run:
        # 학습 때와 같은 순서 13개
        p = predict(age, sex, cp, trestbps, chol, fbs, restecg,
                    thalach, exang, oldpeak, slope, ca, thal)
        level, box = risk_level(p)
        c1, c2 = st.columns(2)
        c1.metric("심장질환 위험도", f"{p * 100:.1f}%")
        with c2:
            box(f"위험 단계: **{level}**")
        st.progress(p)
        if 0.4 <= p < 0.6:
            st.info("판단이 애매한 구간입니다. 담당의 확인 후 재검사를 권장합니다.")
        elif p >= 0.6:
            st.error(URGENT)
    else:
        st.info("왼쪽에 검사 수치 13개를 넣고 [위험도 계산]을 누르세요.")

with tab2:
    st.caption(NOTICE)
    up = st.file_uploader("흉부 X-ray 사진 (PNG · JPG, 흑백)", type=["png", "jpg", "jpeg"])
    if up:
        img = Image.open(up)
        c1, c2 = st.columns(2)
        c1.image(img, caption="올린 사진", width=320)

        # 안전장치: 엉뚱한 사진은 판독하지 않고 멈춤
        if not is_grayscale(img):
            c2.error("흑백 흉부 X-ray 사진만 판독합니다. 컬러 사진은 판독하지 않습니다.")
            st.stop()
        w, h = img.size
        if w < 64 or h < 64:
            c2.error(f"사진이 너무 작습니다({w}×{h}). 가로 · 세로 64픽셀 이상인 사진을 올려 주세요.")
            st.stop()
        brightness = np.array(img.convert("L")).mean()
        if brightness < 30 or brightness > 225:
            c2.error("사진이 너무 어둡거나 너무 밝습니다. 원본 흉부 X-ray 사진을 올려 주세요.")
            st.stop()

        p = predict_xray(img)["심비대"]
        level, box = xray_level(p)
        with c2:
            st.metric("심비대 확률", f"{p * 100:.1f}%")
            box(f"판독: **{level}**")
            st.progress(p)
            if 0.4 <= p < 0.6:
                st.info("판독 보류: 영상의학과 판독 결과를 기다려 주세요.")
            elif p >= 0.6:
                st.error(URGENT)
    else:
        st.info("흉부 X-ray 사진 1장을 올리세요.")