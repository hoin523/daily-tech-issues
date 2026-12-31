# VideoMAE Base: 영상 대부분을 가리고 복원하는 사전학습 모델

조사일: 2026-12-31 (Asia/Seoul)

| 항목 | 확인 내용 | 출처 |
|---|---|---|
| 모델·조직 | `MCG-NJU/videomae-base` / MCG-NJU 연구팀 | [카드](https://huggingface.co/MCG-NJU/videomae-base/blob/dc740ceda42fce44faed2ea03c6d447db72f6af9/README.md) |
| revision | `dc740ceda42fce44faed2ea03c6d447db72f6af9` | [API](https://huggingface.co/api/models/MCG-NJU/videomae-base) |
| 발표일 | 논문 2022-03-23; HF 최초 공개일 확인 불가 | [논문](https://arxiv.org/abs/2203.12602) |
| 기반·용도 | Kinetics-400 자기지도 VideoMAE Base; masked pixel 복원 및 downstream 추가 학습 | [카드](https://huggingface.co/MCG-NJU/videomae-base/blob/dc740ceda42fce44faed2ea03c6d447db72f6af9/README.md) |
| 라이선스 | CC-BY-NC-4.0 | [카드](https://huggingface.co/MCG-NJU/videomae-base/blob/dc740ceda42fce44faed2ea03c6d447db72f6af9/README.md) |
| 관심 지표 | 다운로드 28,398회(최근 한 달), 좋아요 59개(누적), 조사일 확인 | [API](https://huggingface.co/api/models/MCG-NJU/videomae-base) |

기존 models·issues 86개 기록을 읽고 동일 모델·revision 및 미러·양자화 중복이 없음을 확인했다. 전날 언어 인코더에서 영상 자기지도 학습으로 전환했다. trending 순위는 확인 불가이며 다운로드·좋아요는 성능 증거가 아니다.

## 구조와 작동

| 요소 | 고정 config 값 |
|---|---|
| 아키텍처 | VideoMAEForPreTraining |
| encoder | 12블록, hidden 768, FFN 3,072, heads 12 |
| decoder | 4블록, hidden 384, FFN 1,536, heads 6 |
| head dimension | 계산값 encoder 768÷12=64, decoder 384÷6=64 |
| 입력 | RGB, 16프레임, 224×224 |
| patch·tubelet | 공간 16×16, 시간 2프레임 |
| 위치 | 고정 sinusoidal 표현; 텍스트 RoPE·KV heads 설정 해당 없음 |
| 기타 | GELU, QKV bias, dropout 0, norm_pix_loss=true |
| 총·활성 파라미터 | 정확한 HF 총수 확인 불가; MoE 없음 |
| precision | config float32; 실제 학습 precision과 구분 |

출처: [config](https://huggingface.co/MCG-NJU/videomae-base/blob/dc740ceda42fce44faed2ea03c6d447db72f6af9/config.json), [공식 사전학습 구현](https://github.com/MCG-NJU/VideoMAE/blob/14ef8d856287c94ef1f985fe30f958eb4ec2c55d/modeling_pretrain.py). 전체 tubelet 수 계산값은 (16÷2)×(224÷16)²=1,568이다. 이는 학습 epoch나 최대 텍스트 길이가 아니다.

시간 방향으로 이어진 같은 공간 위치를 함께 가리는 tube masking으로 영상의 쉬운 중복 복사를 어렵게 한다. encoder는 보이는 일부 조각에서 표현을 만들고 작은 decoder가 가려진 부분의 픽셀을 복원한다. 정상화된 pixel loss는 분류 정확도와 다른 목표다. [논문](https://arxiv.org/abs/2203.12602), [구현](https://github.com/MCG-NJU/VideoMAE/blob/14ef8d856287c94ef1f985fe30f958eb4ec2c55d/modeling_pretrain.py)

카드의 CLS 설명을 그대로 적용하기보다 실제 pretraining 경로를 봐야 한다. 이 배포 아키텍처는 pixel 복원용이며 분류 fine-tuning 체크포인트와 다르다. 카드에 붙은 video-classification 태그만으로 행동 라벨을 즉시 출력한다고 해석하지 않았다. [카드](https://huggingface.co/MCG-NJU/videomae-base/blob/dc740ceda42fce44faed2ea03c6d447db72f6af9/README.md), [구현](https://github.com/MCG-NJU/VideoMAE/blob/14ef8d856287c94ef1f985fe30f958eb4ec2c55d/modeling_pretrain.py)

## 학습 정보

| 항목 | 공개 범위 |
|---|---|
| 데이터·목표 | Kinetics-400, masked video 복원 |
| epoch·step | 카드 1,600 epoch; 공식 script --epochs 1601. 실제 완료 로그·총 step 확인 불가 |
| masking | tube, ratio 0.9 |
| batch·hardware | script batch 32, 주석 64 GPU(8노드×8); 실제 GPU 기종·누적 확인 불가 |
| optimizer | AdamW, betas (0.9,0.95) |
| schedule | warmup 40 epoch; 명령에서 생략한 실제 LR·scheduler 상세 확인 불가 |
| sampling | 16프레임, sampling_rate 4; 원본 fps와 별개 |
| precision·소비량 | 실제 precision·소비 clip/token 수 확인 불가 |
| 후속 학습 | 이 모델은 pre-trained only; SFT·DPO·RL·LoRA 이력 미공개 |

출처: [카드](https://huggingface.co/MCG-NJU/videomae-base/blob/dc740ceda42fce44faed2ea03c6d447db72f6af9/README.md), [공식 script](https://github.com/MCG-NJU/VideoMAE/blob/14ef8d856287c94ef1f985fe30f958eb4ec2c55d/scripts/kinetics/videomae_vit_base_patch16_224_tubemasking_ratio_0.9_epoch_1600/pretrain.sh). 공개 명령과 HF 가중치의 실제 로그를 대조하지 못했다. GPU당 batch 32·64 GPU·누적 없음이라고 가정하면 global batch 계산값 2,048이지만 실제 실행 확정값은 아니다. 1,600과 1,601 차이를 임의로 보정하지 않았다.

## 평가와 활용 한계

논문의 Kinetics 분류 정확도는 downstream 학습과 평가 조건을 갖춘 결과다. 이를 pixel 복원 모델의 즉시 분류 성능이나 HF revision 실측으로 제시하지 않았다. 카드의 무작위 입력 예제 역시 성능 평가가 아니며 이 revision의 정량 복원·분류 결과는 확인 불가다. [카드](https://huggingface.co/MCG-NJU/videomae-base/blob/dc740ceda42fce44faed2ea03c6d447db72f6af9/README.md), [논문](https://arxiv.org/abs/2203.12602)

영상 표현 학습과 행동 인식 fine-tuning의 출발점으로 활용할 수 있다. 영상 생성 서비스나 자유로운 영상 설명 모델은 아니며 frame sampling·mask 구성과 domain shift를 검증해야 한다. 가중치 다운로드·추론을 하지 않았고 속도·VRAM은 실측하지 않았다.

[TimeSformer](2026-12-10-timesformer-base-k400.md)는 행동 분류용 공간·시간 attention 분리 구조이고, 이 모델은 높은 비율의 masking과 pixel 복원 목표가 핵심이다. [CogVideoX](../10/2026-10-22-cogvideox-2b.md)는 영상 생성 모델로 목적과 평가가 달라 단순 우열을 매길 수 없다. [VideoMAE 설명](https://huggingface.co/MCG-NJU/videomae-base/blob/dc740ceda42fce44faed2ea03c6d447db72f6af9/README.md)
