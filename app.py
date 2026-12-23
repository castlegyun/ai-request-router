"""데모 화면. 실행: streamlit run app.py"""
import streamlit as st
from agent import CONFIG, run

st.set_page_config(page_title="비서에게 한 말 나누기", page_icon="🔀", layout="centered")
st.title("비서에게 한 말 나누기")
st.write("비서에게 하듯 한 줄 적으면, 어떤 종류의 말인지 고르고 종류에 맞게 처리합니다.")

EX = ["플랜모드 사라짐?", "linux.do 좋은 글 보여줘. 파일 저장은 하지 마.", "검은창 왜이렇게 많이뜨는거임? 짜증나게", "검토할 거 있으면 항상 나한테 먼저 넘겨", "ㅇㅇ 지워"]
def use(x): st.session_state.text = x
for c, x in zip(st.columns(len(EX)), EX): c.button(x[:12] + ("…" if len(x) > 12 else ""), help=x, on_click=use, args=(x,), width="stretch")
with st.form("f"):
    text = st.text_area("비서에게 할 말", key="text", height=80)
    save = st.checkbox("새 규칙과 넘긴 말을 파일에 저장", value=False)
    go = st.form_submit_button("보내기", type="primary")

if go and text.strip():
    try:
        with st.spinner("고르고 처리하는 중"): r = run(text.strip(), save=save)
    except Exception as e:
        st.error(f"처리하지 못했습니다: {type(e).__name__}. 키와 인터넷 연결을 확인해 주세요."); st.stop()
    human = r["handoff"] != "없음"
    a, b, c = st.columns(3)
    a.metric("고른 범주", r["category"]); b.metric("확신도", f"{r['confidence']:.0%}"); c.metric("사람에게 넘기기", r["handoff"] if human else "안 넘김")
    if human: st.warning(f"**사람이 확인해야 합니다.** {r['result']['사람에게 넘김']}")
    else:
        with st.container(border=True):
            for k, v in r["result"].items():
                if not v: continue
                st.markdown(f"**{k.replace('_', ' ')}**")
                st.markdown("\n".join(f"- {x}" for x in v) if isinstance(v, list) else v)
    with st.expander("왜 이렇게 처리했나", expanded=True):
        st.markdown(f"- 고른 방법: {r.get('path', CONFIG['router'])}\n- 고른 이유: {r['why']}\n- 읽은 근거: {', '.join(r['evidence']) or '없음'}\n- 처리한 모델: {r['model']}\n- 걸린 시간: {r['sec']}초")
