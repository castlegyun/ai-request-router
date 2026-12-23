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

def handle(said, answer=""):
    st.session_state.pop("r", None)
    try:
        with st.spinner("고르고 처리하는 중"): st.session_state.r = run(said, save=save, answer=answer)
    except Exception as e:
        st.error(f"처리하지 못했습니다: {type(e).__name__}. 키와 인터넷 연결을 확인해 주세요."); st.stop()

if go and text.strip(): handle(text.strip())
if a := st.session_state.pop("pending", None): handle(*a)
if r := st.session_state.get("r"):
    human = r["handoff"] != "없음"
    a, b, c = st.columns(3)
    a.metric("고른 범주", r["category"]); b.metric("확신도", f"{r['confidence']:.0%}"); c.metric("사람에게 넘기기", r["handoff"] if human else "안 넘김")
    if human: st.warning(f"**진행하기 전에 확인이 필요합니다.** {r['result']['멈춘 이유']}")
    if r.get("answer"): st.caption(f"확인 답: {r['answer']}")
    if len(r["result"]) > 1:
        with st.container(border=True):
            for k, v in r["result"].items():
                if k == "멈춘 이유": continue
                if not v: continue
                st.markdown(f"**{k.replace('_', ' ')}**")
                st.markdown("\n".join(f"- {x}" for x in v) if isinstance(v, list) else v)
    if r["result"].get("확인할_것"):
        with st.form("reply", clear_on_submit=True):
            ans = st.text_input("확인 답", placeholder="예: 응, 어제 만든 임시 파일만 지워")
            if st.form_submit_button("답하고 이어서 진행") and ans.strip():
                st.session_state.pending = (r["text"], " / ".join(x for x in (r.get("answer"), ans.strip()) if x)); st.rerun()
    two = "LLM" in r.get("path", "")
    with st.expander("왜 이렇게 처리했나", expanded=True):
        st.markdown("- 확신도 뜻: " + ("첫 모델이 망설여 두 번째 모델이 골랐습니다. 첫 모델도 이 범주로 본 정도이며, 맞을 확률은 아닙니다." if two else "첫 모델이 이 범주를 얼마나 분명하게 골랐는지입니다."))
        st.markdown(f"- 고른 방법: {r.get('path', CONFIG['router'])}\n- 고른 이유: {r['why']}\n- 읽은 근거: {', '.join(r['evidence']) or '없음'}\n- 처리한 모델: {r['model']}\n- 걸린 시간: {r['sec']}초")
