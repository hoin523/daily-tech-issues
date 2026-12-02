# BLIP VQA base: 이미지와 질문을 읽고 짧은 답을 생성하는 세 구성 요소

조사일: 2026-12-02 (한국 시간). 가중치 다운로드·추론·학습 없이 공개 자료를 분석했다.

## 선정과 식별

Hub API의 최근 한 달 다운로드 **344,182회**, 누적 좋아요 **196개**를 확인했다. 관심 지표이며 품질·사용자 수의 증거는 아니다. Helsinki 번역에서 Salesforce 시각 질의응답으로 분야·조직을 바꿨다. 기존 models·issues 61개 기록 전체를 읽고 동일 모델·revision·미러·양자화 분석이 없음을 확인했다. 이전 BLIP captioning과는 질문 encoder가 추가되는 별도 task 체크포인트다. [API](https://huggingface.co/api/models/Salesforce/blip-vqa-base)

| 항목 | 내용 |
|---|---|
| ID / 조직 | `Salesforce/blip-vqa-base` / Salesforce Research |
| revision | `787b3d35d57e49572baabd22884b3d5a05acf072` |
| 기반·용도 | BLIP base 계열의 visual question answering 후속 학습본 |
| 발표 / 조사 | BLIP 논문 v1 2022-01-28 / 조사 2026-12-02. HF 변환본 최초 공개일 확인 불가 |
| 라이선스 | 원 코드 LICENSE는 BSD 3-clause 형식. HF 카드에는 연구 목적 안내가 별도 존재하며 모델 가중치의 독립 라이선스 적용 범위는 확인 불가 |

[카드](https://huggingface.co/Salesforce/blip-vqa-base/blob/787b3d35d57e49572baabd22884b3d5a05acf072/README.md), [논문](https://arxiv.org/abs/2201.12086), [원 코드 라이선스](https://raw.githubusercontent.com/salesforce/BLIP/056a169437371659074aa2732649d5de3bffb4a8/LICENSE.txt). 논문 자체 CC BY 표기를 모델 가중치 라이선스로 옮기지 않았다.

## 구조

| 항목 | 확인값 |
|---|---|
| 전체 구조 | vision encoder + 질문 text encoder + 답변 text decoder |
| vision | ViT 12층, hidden 768, FFN 3,072, head 12 |
| text | config 12층·hidden 768·FFN 3,072·head 12를 encoder·decoder가 각각 사용 |
| head dimension | `768÷12=64`: 계산값. 표준 MHA의 KV도 12개 |
| 이미지 | config 384×384, patch 16 |
| 시각 토큰 | `(384÷16)²=576`패치, CLS 포함 577개: 계산값 |
| text vocab·position | 30,524 / 512 |
| activation·dropout | GELU, text hidden·attention 0.0, vision attention 0.0 |
| attention 역할 | 시각·질문 문맥을 결합하고 decoder가 답을 생성 |
| 총·활성 파라미터 | 이 revision의 정확한 trainable 계수 확인 불가. MoE 해당 없음 |

[고정 config](https://huggingface.co/Salesforce/blip-vqa-base/blob/787b3d35d57e49572baabd22884b3d5a05acf072/config.json), [공식 라이브러리 구성](https://github.com/huggingface/transformers/blob/v4.45.2/src/transformers/models/blip/modeling_blip.py). 단일 36층 직렬 네트워크로 설명하지 않는다. position encoding 세부 구현은 이번 조사에서 확인 불가로 남긴다.

질문 encoder는 이미지 정보를 참고해 “몇 마리인가?” 같은 질문을 해석하고 답변 decoder는 그 표현을 바탕으로 다음 답변 토큰을 예측한다. 단순 이미지 캡션 모델이나 고정 범주 분류기와 입출력이 다르다. 카드의 captioning 안내 문구보다 실제 `BlipForQuestionAnswering` 클래스와 질문 입력 예제를 기준으로 읽었다. [카드](https://huggingface.co/Salesforce/blip-vqa-base/blob/787b3d35d57e49572baabd22884b3d5a05acf072/README.md), [구현](https://github.com/huggingface/transformers/blob/v4.45.2/src/transformers/models/blip/modeling_blip.py)

## 학습 공개 범위와 원본 recipe

| 항목 | 확인 내용 |
|---|---|
| 사전학습 | BLIP의 이미지·텍스트 학습과 caption 생성·필터링 접근. 이 VQA revision의 정확한 기반 실행 로그 확인 불가 |
| VQA 데이터 | 공식 config train_files: vqa_train, vqa_val, vg_qa |
| 후속 epoch | 원본 VQA 예제 max_epoch 10 |
| optimizer step | 총 실행값 확인 불가 |
| batch | 원 config batch_size_train 16. 실제 전체 장치 batch 확인 불가 |
| gradient accumulation | 실제 적용값 확인 불가 |
| LR·weight decay | 원 config init_lr 2e-5, min_lr 0, weight_decay 0.05 |
| optimizer·scheduler | 해당 원 실행의 상세 알고리즘·곡선 확인 불가 |
| precision·장비 | 배포 config float32. 실제 학습 precision·장비 확인 불가 |
| SFT·DPO·RL·LoRA | VQA 지도 후속 학습과 구분. 해당 대화 학습 단계 적용 미공개 |

[공식 VQA 설정](https://raw.githubusercontent.com/salesforce/BLIP/056a169437371659074aa2732649d5de3bffb4a8/configs/vqa.yaml), [원 VQA 모델 코드](https://raw.githubusercontent.com/salesforce/BLIP/056a169437371659074aa2732649d5de3bffb4a8/models/blip_vqa.py), [논문](https://arxiv.org/abs/2201.12086). 공개 예제의 10 epoch를 해당 HF revision의 실행 로그로 확정하지 않았다.

원 VQA config의 image_size는 **480**인 반면 HF config는 **384**다. 또한 원 예제는 `inference=rank`, 후보 k_test 128인데 HF 카드 예제는 자유 생성 `generate`를 호출한다. 변환본과 원 평가 recipe를 동일하다고 가정하지 않는다. 12층·position 512·생성 max_length 20은 학습 epoch가 아니다. [원 설정](https://raw.githubusercontent.com/salesforce/BLIP/056a169437371659074aa2732649d5de3bffb4a8/configs/vqa.yaml), [HF config](https://huggingface.co/Salesforce/blip-vqa-base/blob/787b3d35d57e49572baabd22884b3d5a05acf072/config.json), [사용 예제](https://huggingface.co/Salesforce/blip-vqa-base/blob/787b3d35d57e49572baabd22884b3d5a05acf072/README.md)

## 평가와 활용 한계

논문 초록의 VQA 개선 +1.6%는 연구 비교 결과이며 이 HF revision의 고정 평가 점수가 아니다. 카드의 개 한 마리 예시도 정량 평가가 아니다. VQA의 답변 정규화·복수 정답 처리, rank 후보 목록·생성 방식, 이미지 해상도가 같아야 비교할 수 있다. 이 revision과 일대일 대응하는 test split·평가 설정·점수는 이번에 확인하지 못해 정량 성능은 확인 불가로 남긴다. [논문](https://arxiv.org/abs/2201.12086), [카드](https://huggingface.co/Salesforce/blip-vqa-base/blob/787b3d35d57e49572baabd22884b3d5a05acf072/README.md)

기존 [BLIP image captioning](../10/2026-10-15-blip-image-captioning-base.md)은 이미지 설명용이고 오늘은 질문에 조건화한 답변 모델이다. [BLIP-2](../11/2026-11-04-blip2-opt-2-7b.md)의 Q-Former·OPT 구조도 오늘 모델에 존재한다고 설명하지 않는다.

분석상 영어 이미지 질의응답 연구의 기준점으로 활용할 수 있다. 숫자 세기·작은 물체·OCR·새 도메인·한국어 질문은 별도 검증이 필요하며 답변을 이미지의 검증된 사실로 취급할 수 없다. 속도·VRAM·사용자 이미지 정확도는 실측하지 않았다.
