# 비서에게 한 말 나누기

AI 비서에게 던진 말 한 줄을 다섯 종류로 나눠 다르게 처리하는 라우팅 에이전트입니다. 애매하면 바로 하지 않고 먼저 물어본 뒤, 답을 받아 이어서 처리합니다.

자세한 설계와 측정 결과는 [REPORT.md](REPORT.md)에 있습니다.

![데모 화면](docs/img/human.png)

## 실행

```bash
pip install -r requirements.txt
cp .env.example .env          # OPENAI_API_KEY 를 채운다
streamlit run app.py          # 데모 화면
python agent.py "플랜모드 사라짐?"   # 화면 없이 한 줄 실행
```

## 시험과 채점

```bash
python tests/test_flow.py          # 키 없이 가짜 모델로 흐름 시험
python evaluate.py tune            # 라우터 비교(조정용)
python evaluate.py final           # 2차 시험: 범주와 되묻기
python evaluate.py grade-final     # 2차 시험: 처리 결과 채점
```

`data/evalset.csv`의 문장은 내가 실제로 한 말에서 개인정보를 가린 것입니다. 원본과 API 키는 저장소에 없습니다.
