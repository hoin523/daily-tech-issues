# UDOP Large: 문서의 글자·이미지·좌표를 함께 읽는 생성 모델

조사일: 2026-12-27 (Asia/Seoul)

| 항목 | 확인 내용 | 출처 |
|---|---|---|
| 모델·조직 | `microsoft/udop-large` / Microsoft | [카드](https://huggingface.co/microsoft/udop-large/blob/2d5f5b18aa2a3ad6b551933582ca49265f45afcf/README.md) |
| revision | `2d5f5b18aa2a3ad6b551933582ca49265f45afcf` | [API](https://huggingface.co/api/models/microsoft/udop-large) |
| 발표일 | 논문 2022-12-05; Microsoft 데이터 요약은 모델 공개일 2024-02-26 기재 | [논문](https://arxiv.org/abs/2212.02623), [데이터 요약](https://huggingface.co/microsoft/udop-large/blob/2d5f5b18aa2a3ad6b551933582ca49265f45afcf/data_summary_card.md) |
| 기반·라이선스 | T5 기반 encoder-decoder / MIT | [카드](https://huggingface.co/microsoft/udop-large/blob/2d5f5b18aa2a3ad6b551933582ca49265f45afcf/README.md) |
| 공개 관심 | 다운로드 3,011회(최근 한 달), 좋아요 126개(누적), 조사일 확인 | [API](https://huggingface.co/api/models/microsoft/udop-large) |

기존 models·issues 82개 기록을 읽고 동일 모델의 구조 분석과 미러·양자화 중복이 없음을 확인했다. 최근 텍스트 생성에 이어 문서 멀티모달로 선정했다. trending 순위는 확인 불가이며 다운로드·좋아요는 성능 증거가 아니다.

## 구조와 동작

| 구성 | 고정 config 값 |
|---|---|
| 유형 | UdopForConditionalGeneration |
| encoder·decoder | 각각 24블록 |
| hidden·FFN | 1,024 / 4,096, ReLU |
| heads·head dimension | 16 / d_kv 64; 16×64=1,024 |
| KV heads | 별도 GQA 구성값 없음 |
| 이미지 | RGB 224×224, patch 16×16 |
| 위치 | 1D·horizontal·vertical 상대 bias, buckets 32, max distance 128; 2D 위치 설정 1,024 |
| vocabulary | 33,201 |
| dropout·precision | 0.1 / config float32; 실제 학습 정밀도와 구분 |
| 총·활성 파라미터 | 정확한 체크포인트 총수 확인 불가; MoE 없음 |
| 입력 길이 | 검증된 최대 텍스트 길이 확인 불가; 2D 위치 값은 context length가 아님 |

출처: [config](https://huggingface.co/microsoft/udop-large/blob/2d5f5b18aa2a3ad6b551933582ca49265f45afcf/config.json), [Transformers 공식 구현](https://github.com/huggingface/transformers/blob/v4.39.0/src/transformers/models/udop/modeling_udop.py). 패치 수 계산값은 (224÷16)²=196이며 OCR 토큰이나 특수 토큰을 포함한 전체 시퀀스 길이가 아니다.

페이지 이미지와 OCR 단어·좌표를 함께 입력한다. 글자가 무엇인지뿐 아니라 페이지 어디에 놓였는지와 주변 시각 정보를 연결해 표현하고, decoder가 질문에 대한 답변 문자열을 생성한다. 예를 들어 날짜를 묻는 질문에서는 OCR 내용과 양식 배치를 함께 이용할 수 있다. 카드 예제의 apply_ocr=False는 OCR이 이미 준비됐다는 뜻이며 모델이 OCR 입력 없이 같은 절차를 수행한다는 의미가 아니다. [사용법](https://huggingface.co/microsoft/udop-large/blob/2d5f5b18aa2a3ad6b551933582ca49265f45afcf/README.md)

논문은 문서 이해와 생성의 통합을 연구하지만, 이 HF 아키텍처의 텍스트 생성 기능만으로 논문의 모든 이미지 편집 경로가 배포됐다고 판단하지 않았다. [논문](https://arxiv.org/abs/2212.02623), [구현](https://github.com/huggingface/transformers/blob/v4.39.0/src/transformers/models/udop/modeling_udop.py)

## 학습 정보와 검증 범위

| 항목 | 확인 범위 |
|---|---|
| 사전학습 | 논문은 비지도 문서 자료와 다양한 지도 자료의 통합을 설명 |
| 데이터 | Microsoft 요약은 스캔 문서·OCR 등과 넓은 token 범위를 제시; 정확한 이 revision 소비량 확인 불가 |
| epoch·step | 실제 완료 epoch·optimizer step 확인 불가 |
| batch·누적 | 실제 batch size·gradient accumulation 확인 불가 |
| LR·scheduler·optimizer | 이 revision의 실행 설정 확인 불가 |
| precision·hardware | 실제 학습 precision·장비·대수 확인 불가 |
| 후속 학습 | SFT·DPO·RL·LoRA별 실행 이력 미공개 |

출처: [논문](https://arxiv.org/abs/2212.02623), [데이터 요약](https://huggingface.co/microsoft/udop-large/blob/2d5f5b18aa2a3ad6b551933582ca49265f45afcf/data_summary_card.md), [카드](https://huggingface.co/microsoft/udop-large/blob/2d5f5b18aa2a3ad6b551933582ca49265f45afcf/README.md). 데이터 요약은 여러 version 이름을 함께 기재하므로 이름에 포함된 300k를 이 가중치의 완료 step으로 쓰지 않았다. 24블록으로 epoch를 추정하지 않는다. 공개 추론 구현은 확인했지만 원 학습 설정과의 대응은 확인 불가다.

## 평가와 활용

카드의 날짜 응답 예시는 입출력 사용법이며 정량 성능 평가가 아니다. 논문의 여러 문서 benchmark 결과와 이 HF revision의 가중치·전처리·fine-tuning 조건을 대조하지 못해 task별 정확도는 확인 불가로 남겼다. 문서 QA와 분류·레이아웃 평가는 지표가 달라 하나의 숫자로 비교할 수 없다. [카드](https://huggingface.co/microsoft/udop-large/blob/2d5f5b18aa2a3ad6b551933582ca49265f45afcf/README.md), [논문](https://arxiv.org/abs/2212.02623)

문서 질의응답·파싱 실험에 활용할 수 있으나 OCR 오류와 좌표 불일치가 답변에 영향을 줄 수 있다. 한국어 양식·작은 글씨·긴 다중 페이지 문서는 별도 평가가 필요하다. 가중치 다운로드·추론을 하지 않았고 속도·VRAM을 실측하지 않았다.

[DiT](2026-12-13-dit-base-rvlcdip.md)는 문서 픽셀 분류, [LayoutLMv3](../11/2026-11-25-layoutlmv3-base.md)는 문서 표현 모델로 분석했다. UDOP는 OCR·이미지·좌표를 사용해 텍스트 답을 생성하는 경로가 특징이다. 동일 조건 평가 없이 품질 순위를 정하지 않는다. [모델 설명](https://huggingface.co/microsoft/udop-large/blob/2d5f5b18aa2a3ad6b551933582ca49265f45afcf/README.md)
