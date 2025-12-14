# =======================================================
# ⚡ Powerball Prediction Simulator (배치 시뮬레이션)
#   - history_all.csv를 순차적으로 처리하여 예측 정확도 분석
#   - 연속 오류 횟수 및 통계 수집
# =======================================================
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import os
import time
from collections import defaultdict
from datetime import datetime

# =======================================================
# ✅ 설정값 (최적화된 버전)
# =======================================================
SEQ_LEN = 1800  # 정확도 향상을 위해 시퀀스 길이 증가
EPOCHS = 4  # 정확도 향상을 위해 epoch 증가
LR = 0.0005  # 더 안정적인 학습률
# RTX 3080Ti (12GB VRAM) 최적화
BATCH_SIZE = 128 if torch.cuda.is_available() else 32  # CUDA 사용 시 큰 배치
BASE_ALPHA = 0.50  # 패턴 매칭 비중 더 증가 (정확도 향상) - 전재산 보호를 위해 패턴에 더 의존
PATTERN_MAX = 15  # 더 긴 패턴 탐색
PATTERN_MIN = 4
HAMMING_TOLERANCE = 2
PATTERN_SEARCH_LIMIT = 1500  # 더 넓은 패턴 탐색

# CUDA 강제 사용 (RTX 3080Ti)
if torch.cuda.is_available():
    DEVICE = "cuda"
    # CUDA 최적화 설정
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True  # 입력 크기가 고정일 때 최적화
    torch.backends.cudnn.deterministic = False  # 속도 우선
    # Mixed precision training을 위한 설정
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"🚀 CUDA 활성화: {torch.cuda.get_device_name(0)}")
    print(f"📊 CUDA 메모리: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
else:
    DEVICE = "cpu"
    print("⚠️ CUDA 사용 불가, CPU 사용")

DROPOUT = 0.2  # 드롭아웃 비율
HIDDEN_SIZE = 256  # 더 큰 hidden size
NUM_LAYERS = 3  # 더 깊은 네트워크

DATA_FILE = "powerball_history_all.csv"
OUTPUT_FILE = "simulation_results.csv"
SUMMARY_FILE = "simulation_summary.txt"

print(f"⚙️  최종 Device: {DEVICE}")
print(f"⚙️  Batch Size: {BATCH_SIZE}")


# =======================================================
# ✅ 고성능 모델 1: Bidirectional LSTM (양방향 학습)
# =======================================================
class BiLSTMModel(nn.Module):
    def __init__(self, input_size=2, hidden_size=256, num_layers=3, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size, 
            hidden_size, 
            num_layers, 
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.dropout = nn.Dropout(dropout)
        # Bidirectional이므로 hidden_size * 2
        self.fc1 = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 2)
        )
        self.fc2 = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 2)
        )
    
    def forward(self, x):
        out, _ = self.lstm(x)
        last = out[:, -1, :]  # 마지막 타임스텝
        last = self.dropout(last)
        return self.fc1(last), self.fc2(last)


# =======================================================
# ✅ 고성능 모델 2: Transformer 기반 (Attention 메커니즘)
# =======================================================
class TransformerModel(nn.Module):
    def __init__(self, input_size=2, d_model=256, nhead=8, num_layers=3, dropout=0.2, max_seq_len=2000):
        super().__init__()
        self.input_proj = nn.Linear(input_size, d_model)
        # 동적 positional encoding을 위한 최대 길이
        self.max_seq_len = max_seq_len
        self.pos_encoder = nn.Parameter(torch.randn(1, max_seq_len, d_model))
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.dropout = nn.Dropout(dropout)
        
        self.fc1 = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 2)
        )
        self.fc2 = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 2)
        )
    
    def forward(self, x):
        seq_len = x.size(1)
        # Input projection
        x = self.input_proj(x)
        # Positional encoding (동적으로 처리)
        if seq_len <= self.max_seq_len:
            pos_enc = self.pos_encoder[:, :seq_len, :]
        else:
            # 시퀀스가 더 길면 잘라서 사용
            pos_enc = self.pos_encoder[:, -seq_len:, :]
        x = x + pos_enc
        # Transformer encoding
        out = self.transformer(x)
        # 마지막 타임스텝 사용
        last = out[:, -1, :]
        last = self.dropout(last)
        return self.fc1(last), self.fc2(last)


# =======================================================
# ✅ 고성능 모델 3: CNN-LSTM 하이브리드
# =======================================================
class CNNLSTMModel(nn.Module):
    def __init__(self, input_size=2, hidden_size=256, num_layers=2, dropout=0.2):
        super().__init__()
        # CNN으로 로컬 패턴 추출
        self.conv1 = nn.Conv1d(input_size, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        
        # LSTM으로 시계열 학습
        self.lstm = nn.LSTM(
            128, 
            hidden_size, 
            num_layers, 
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.dropout = nn.Dropout(dropout)
        
        self.fc1 = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 2)
        )
        self.fc2 = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 2)
        )
    
    def forward(self, x):
        # (batch, seq, features) -> (batch, features, seq) for Conv1d
        x = x.transpose(1, 2)
        x = torch.relu(self.bn1(self.conv1(x)))
        x = torch.relu(self.bn2(self.conv2(x)))
        # 다시 (batch, seq, features)로 변환
        x = x.transpose(1, 2)
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        last = self.dropout(last)
        return self.fc1(last), self.fc2(last)


# =======================================================
# ✅ 앙상블 모델 (여러 모델의 예측 결합)
# =======================================================
class EnsembleModel:
    def __init__(self, device):
        self.device = device
        self.models = {
            'bilstm': BiLSTMModel(input_size=2, hidden_size=HIDDEN_SIZE, num_layers=NUM_LAYERS, dropout=DROPOUT).to(device),
            'transformer': TransformerModel(input_size=2, d_model=HIDDEN_SIZE, nhead=8, num_layers=3, dropout=DROPOUT, max_seq_len=SEQ_LEN).to(device),
            'cnnlstm': CNNLSTMModel(input_size=2, hidden_size=HIDDEN_SIZE, num_layers=2, dropout=DROPOUT).to(device)
        }
        # 모델별 가중치 (성능에 따라 조정 가능)
        self.weights = {
            'bilstm': 0.4,
            'transformer': 0.35,
            'cnnlstm': 0.25
        }
    
    def predict(self, x):
        """앙상블 예측 (CUDA 최적화)"""
        probs_odd = []
        probs_under = []
        
        use_amp = self.device == "cuda"
        
        for name, model in self.models.items():
            model.eval()
            with torch.no_grad():
                if use_amp:
                    with torch.cuda.amp.autocast():
                        out1, out2 = model(x)
                else:
                    out1, out2 = model(x)
                prob1 = torch.softmax(out1, dim=1)[0, 1].item()
                prob2 = torch.softmax(out2, dim=1)[0, 1].item()
                probs_odd.append(prob1 * self.weights[name])
                probs_under.append(prob2 * self.weights[name])
        
        # 가중 평균
        ensemble_prob_odd = sum(probs_odd)
        ensemble_prob_under = sum(probs_under)
        
        return ensemble_prob_odd, ensemble_prob_under
    
    def train_models(self, batch_X, batch_y1, batch_y2, epochs=3):
        """모든 모델 학습 (CUDA 최적화)"""
        criterion = nn.CrossEntropyLoss()
        
        # Mixed precision training (CUDA 사용 시)
        use_amp = self.device == "cuda"
        scaler = torch.cuda.amp.GradScaler() if use_amp else None
        
        # CUDA 사용 확인
        if self.device == "cuda":
            print(f"  🔥 CUDA 학습 모드 활성화 (Mixed Precision: {use_amp})")
        
        for name, model in self.models.items():
            optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
            
            model.train()
            best_loss = float('inf')
            patience = 0
            
            # 데이터를 미리 GPU로 전송 (메모리 효율)
            if self.device == "cuda":
                torch.cuda.empty_cache()  # 메모리 정리
                print(f"  📊 {name} 모델 학습 시작 (CUDA)")
            
            for epoch in range(epochs):
                indices = np.random.permutation(len(batch_X))
                epoch_loss = 0.0
                batch_count = 0
                
                for batch_start in range(0, len(batch_X), BATCH_SIZE):
                    batch_end = min(batch_start + BATCH_SIZE, len(batch_X))
                    batch_indices = indices[batch_start:batch_end]
                    
                    # 배치 데이터 준비 (리스트 컴프리헨션으로 빠르게)
                    X_batch = torch.tensor(
                        np.array([batch_X[i] for i in batch_indices]), 
                        dtype=torch.float32
                    ).to(self.device, non_blocking=True)  # non_blocking으로 비동기 전송
                    y1_batch = torch.tensor(
                        [batch_y1[i] for i in batch_indices], 
                        dtype=torch.long
                    ).to(self.device, non_blocking=True)
                    y2_batch = torch.tensor(
                        [batch_y2[i] for i in batch_indices], 
                        dtype=torch.long
                    ).to(self.device, non_blocking=True)
                    
                    optimizer.zero_grad()
                    
                    # Mixed precision training
                    if use_amp:
                        with torch.cuda.amp.autocast():
                            out1, out2 = model(X_batch)
                            loss = criterion(out1, y1_batch) + criterion(out2, y2_batch)
                        
                        scaler.scale(loss).backward()
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        out1, out2 = model(X_batch)
                        loss = criterion(out1, y1_batch) + criterion(out2, y2_batch)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        optimizer.step()
                    
                    epoch_loss += loss.item()
                    batch_count += 1
                
                avg_loss = epoch_loss / batch_count
                scheduler.step(avg_loss)
                
                if avg_loss < best_loss:
                    best_loss = avg_loss
                    patience = 0
                else:
                    patience += 1
                    if patience >= 2:
                        break
    
    def get_state_dict(self):
        """모든 모델의 상태 저장"""
        return {name: model.state_dict() for name, model in self.models.items()}
    
    def load_state_dict(self, state_dict):
        """모든 모델의 상태 로드"""
        for name, model in self.models.items():
            if name in state_dict:
                try:
                    model.load_state_dict(state_dict[name])
                except:
                    pass


# =======================================================
# ✅ 개선된 패턴 예측 함수 (시간 가중치 추가)
# =======================================================
def fast_pattern_predict(series, max_len=15, min_len=4, tolerance=2):
    total_score, weighted_sum = 0.0, 0.0
    if len(series) < max_len + 1:
        return 0.5
    recent_window = np.array(series[-PATTERN_SEARCH_LIMIT:])
    window_len = len(recent_window)
    
    # 여러 패턴 길이에 대해 가중 평균
    for length in range(max_len, min_len - 1, -1):
        if window_len <= length:
            continue
        recent = recent_window[-length:]
        matches = []
        match_weights = []  # 시간 가중치
        
        for i in range(window_len - length - 1):
            past_seq = np.array(recent_window[i:i+length])
            distance = np.sum(past_seq != recent)
            if distance <= tolerance:
                next_val = recent_window[i+length]
                matches.append(next_val)
                # 최근 패턴일수록 높은 가중치 (지수 감쇠, 더 강하게)
                time_weight = np.exp(-(window_len - i - length) / (window_len * 0.2))
                match_weights.append(time_weight)
        
        if matches:
            # 가중 평균 사용
            if match_weights:
                weighted_matches = np.array(matches) * np.array(match_weights)
                prob = np.sum(weighted_matches) / np.sum(match_weights)
            else:
                prob = np.mean(matches)
            
            # 패턴 길이에 따른 가중치 (더 긴 패턴에 더 높은 가중치)
            score = (length / max_len) ** 1.5  # 지수 가중치
            total_score += score
            weighted_sum += prob * score
    
    if total_score == 0:
        return 0.5
    return weighted_sum / total_score


# =======================================================
# ✅ 앙상블 기반 예측 함수 (최고 정확도)
# =======================================================
def predict_at_index(data, vals1, vals2, index, ensemble_state=None):
    """
    특정 인덱스에서 이전 데이터로 학습하고 다음 회차 예측 (앙상블 모델 사용)
    
    Args:
        data: 전체 데이터프레임
        vals1: 홀/짝 이진 배열
        vals2: 언더/오버 이진 배열
        index: 예측할 인덱스 (index+1이 실제 결과)
        ensemble_state: 이전 앙상블 모델 상태 (None이면 새로 생성)
    
    Returns:
        예측 결과 딕셔너리
    """
    if index < SEQ_LEN:
        return None  # 학습 데이터 부족
    
    # 앙상블 모델 초기화
    ensemble = EnsembleModel(DEVICE)
    
    # 이전 모델 상태 로드 (있다면)
    if ensemble_state is not None:
        try:
            ensemble.load_state_dict(ensemble_state)
        except:
            pass  # 모델 구조가 다르면 무시
    
    # 학습 데이터 범위 (최근 데이터에 더 집중)
    train_start = max(0, index - SEQ_LEN * 1.5)
    train_end = index
    
    # 배치 데이터 준비
    batch_X = []
    batch_y1 = []
    batch_y2 = []
    
    for i in range(train_start, train_end - SEQ_LEN):
        X = np.column_stack([vals1[i:i+SEQ_LEN], vals2[i:i+SEQ_LEN]])
        y1 = vals1[i+SEQ_LEN]
        y2 = vals2[i+SEQ_LEN]
        batch_X.append(X)
        batch_y1.append(y1)
        batch_y2.append(y2)
    
    if len(batch_X) == 0:
        return None
    
    # 앙상블 모델 학습 (모든 모델 동시 학습)
    ensemble.train_models(batch_X, batch_y1, batch_y2, epochs=EPOCHS)
    
    # 예측 수행 (앙상블)
    X_seq = np.column_stack([vals1[index-SEQ_LEN:index], vals2[index-SEQ_LEN:index]])
    X_tensor = torch.tensor(X_seq, dtype=torch.float32).unsqueeze(0).to(DEVICE)
    
    # 앙상블 예측
    prob1, prob2 = ensemble.predict(X_tensor)
    
    # 패턴 예측
    pattern_prob_odd = fast_pattern_predict(vals1[:index])
    pattern_prob_under = fast_pattern_predict(vals2[:index])
    
    # 이동 평균 기반 보정 (추가 피처)
    if index >= 10:
        recent_odd = np.mean(vals1[index-10:index])
        recent_under = np.mean(vals2[index-10:index])
        # 최근 추세 반영
        trend_weight = 0.08
        prob1 = prob1 * (1 - trend_weight) + recent_odd * trend_weight
        prob2 = prob2 * (1 - trend_weight) + recent_under * trend_weight
    
    # 하이브리드 예측 (앙상블 + 패턴)
    hybrid_prob_odd = BASE_ALPHA * prob1 + (1 - BASE_ALPHA) * pattern_prob_odd
    hybrid_prob_under = BASE_ALPHA * prob2 + (1 - BASE_ALPHA) * pattern_prob_under
    
    # 확률 보정 (0.5에 가까우면 더 보수적으로)
    if abs(hybrid_prob_odd - 0.5) < 0.03:
        hybrid_prob_odd = 0.5 + (hybrid_prob_odd - 0.5) * 0.3
    if abs(hybrid_prob_under - 0.03) < 0.03:
        hybrid_prob_under = 0.5 + (hybrid_prob_under - 0.5) * 0.3
    
    next_odd = "홀" if hybrid_prob_odd >= 0.5 else "짝"
    next_under = "언더" if hybrid_prob_under >= 0.5 else "오버"
    
    # 실제 결과
    actual_odd = data.iloc[index]["odd_even"]
    actual_under = data.iloc[index]["under_over"]
    
    # 정확도 계산
    correct_odd = (next_odd == actual_odd)
    correct_under = (next_under == actual_under)
    correct_both = correct_odd and correct_under
    
    return {
        "index": index,
        "round": data.iloc[index]["round"],
        "date": data.iloc[index]["date"],
        "pred_odd": next_odd,
        "actual_odd": actual_odd,
        "pred_under": next_under,
        "actual_under": actual_under,
        "odd_prob": round(hybrid_prob_odd, 3),
        "under_prob": round(hybrid_prob_under, 3),
        "correct_odd": correct_odd,
        "correct_under": correct_under,
        "correct_both": correct_both,
        "model_state": ensemble.get_state_dict()  # 앙상블 상태 저장
    }


# =======================================================
# ✅ 배치 시뮬레이션 실행
# =======================================================
def run_simulation(start_index=None, end_index=None, step=1):
    """
    전체 데이터에 대해 시뮬레이션 실행
    
    Args:
        start_index: 시작 인덱스 (None이면 SEQ_LEN)
        end_index: 종료 인덱스 (None이면 전체)
        step: 몇 개씩 건너뛸지 (1이면 모두)
    """
    print("📖 데이터 로딩 중...")
    data = pd.read_csv(DATA_FILE)
    data["odd_even_bin"] = (data["odd_even"] == "홀").astype(int)
    data["under_over_bin"] = (data["under_over"] == "언더").astype(int)
    vals1 = data["odd_even_bin"].values
    vals2 = data["under_over_bin"].values
    total_rows = len(data)
    
    # 시뮬레이션 범위 설정
    if start_index is None:
        start_index = SEQ_LEN
    if end_index is None:
        end_index = total_rows - 1
    
    print(f"🎯 시뮬레이션 범위: {start_index} ~ {end_index} (총 {(end_index - start_index) // step + 1}회)")
    print(f"⚙️  모델: 앙상블 (BiLSTM + Transformer + CNN-LSTM)")
    print(f"⚙️  설정: SEQ_LEN={SEQ_LEN}, HIDDEN={HIDDEN_SIZE}, LAYERS={NUM_LAYERS}, EPOCHS={EPOCHS}")
    print(f"⏳ 예상 소요 시간: 약 {(end_index - start_index) // step * 5 // 60}분 (GPU 사용 시 더 빠름)\n")
    
    results = []
    model_state = None
    
    # 통계 변수
    stats = {
        "total": 0,
        "correct_odd": 0,
        "correct_under": 0,
        "correct_both": 0,
        "consecutive_errors": [],
        "current_error_streak": 0,
        "max_error_streak": 0,
        "error_streaks": []  # 연속 오류 구간들
    }
    
    start_time = time.time()
    
    for i in range(start_index, end_index + 1, step):
        if i % 50 == 0 or i == start_index:
            elapsed = time.time() - start_time
            if stats["total"] > 0:
                avg_time = elapsed / stats["total"]
                remaining = (end_index - i) * avg_time
                progress_pct = (i - start_index) * 100 // (end_index - start_index + 1)
                current_acc = stats["correct_both"] / stats["total"] * 100 if stats["total"] > 0 else 0
                print(f"📊 진행: {i}/{end_index} ({progress_pct}%) | "
                      f"정확도: {current_acc:.2f}% | "
                      f"예상 남은 시간: {remaining/60:.1f}분")
        
        try:
            result = predict_at_index(data, vals1, vals2, i, model_state)
            if result is None:
                continue
            
            results.append(result)
            stats["total"] += 1
            
            # 정확도 업데이트
            if result["correct_odd"]:
                stats["correct_odd"] += 1
            if result["correct_under"]:
                stats["correct_under"] += 1
            if result["correct_both"]:
                stats["correct_both"] += 1
            
            # 연속 오류 추적
            if not result["correct_both"]:
                stats["current_error_streak"] += 1
            else:
                if stats["current_error_streak"] > 0:
                    error_start_idx = len(results) - stats["current_error_streak"] - 1
                    if error_start_idx >= 0:
                        stats["error_streaks"].append({
                            "start": results[error_start_idx]["round"],
                            "end": result["round"],
                            "length": stats["current_error_streak"]
                        })
                stats["max_error_streak"] = max(stats["max_error_streak"], stats["current_error_streak"])
                stats["current_error_streak"] = 0
            
            # 모델 상태 저장 (다음 반복에서 재사용, 메모리 절약을 위해 주기적으로만)
            if i % 10 == 0 or stats["total"] % 10 == 0:  # 10개마다만 저장
                model_state = result["model_state"]
            else:
                model_state = None  # 메모리 절약
            
        except Exception as e:
            print(f"❌ 인덱스 {i}에서 오류: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # 마지막 연속 오류 처리
    if stats["current_error_streak"] > 0:
        stats["max_error_streak"] = max(stats["max_error_streak"], stats["current_error_streak"])
        if len(results) >= stats["current_error_streak"]:
            stats["error_streaks"].append({
                "start": results[-stats["current_error_streak"]]["round"],
                "end": results[-1]["round"],
                "length": stats["current_error_streak"]
            })
    
    # 결과 저장
    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
    print(f"\n✅ 상세 결과 저장: {OUTPUT_FILE}")
    
    # 통계 요약 저장
    save_summary(stats, results_df)
    
    return results_df, stats


# =======================================================
# ✅ 통계 요약 저장
# =======================================================
def save_summary(stats, results_df):
    """통계 요약을 파일로 저장"""
    with open(SUMMARY_FILE, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write("🔮 Powerball 예측 시뮬레이션 결과 요약\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"📅 생성 시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("-" * 60 + "\n")
        f.write("📊 전체 통계\n")
        f.write("-" * 60 + "\n")
        f.write(f"총 예측 횟수: {stats['total']:,}회\n")
        f.write(f"홀/짝 정확도: {stats['correct_odd']}/{stats['total']} = {stats['correct_odd']/stats['total']*100:.2f}%\n")
        f.write(f"언더/오버 정확도: {stats['correct_under']}/{stats['total']} = {stats['correct_under']/stats['total']*100:.2f}%\n")
        f.write(f"둘 다 맞춘 횟수: {stats['correct_both']}/{stats['total']} = {stats['correct_both']/stats['total']*100:.2f}%\n\n")
        
        f.write("-" * 60 + "\n")
        f.write("❌ 연속 오류 분석\n")
        f.write("-" * 60 + "\n")
        f.write(f"최대 연속 오류: {stats['max_error_streak']}회\n")
        f.write(f"연속 오류 구간 수: {len(stats['error_streaks'])}개\n\n")
        
        if stats['error_streaks']:
            f.write("주요 연속 오류 구간 (상위 10개):\n")
            sorted_streaks = sorted(stats['error_streaks'], key=lambda x: x['length'], reverse=True)[:10]
            for idx, streak in enumerate(sorted_streaks, 1):
                f.write(f"  {idx}. 회차 {streak['start']} ~ {streak['end']}: {streak['length']}회 연속 오류\n")
        
        f.write("\n" + "-" * 60 + "\n")
        f.write("📈 구간별 정확도 (100회 단위)\n")
        f.write("-" * 60 + "\n")
        
        # 100회 단위로 정확도 계산
        for start in range(0, len(results_df), 100):
            end = min(start + 100, len(results_df))
            segment = results_df.iloc[start:end]
            odd_acc = segment["correct_odd"].sum() / len(segment) * 100
            under_acc = segment["correct_under"].sum() / len(segment) * 100
            both_acc = segment["correct_both"].sum() / len(segment) * 100
            f.write(f"  {start+1}~{end}회: 홀/짝 {odd_acc:.1f}%, 언더/오버 {under_acc:.1f}%, 둘 다 {both_acc:.1f}%\n")
        
        f.write("\n" + "-" * 60 + "\n")
        f.write("📊 확률 분포 분석\n")
        f.write("-" * 60 + "\n")
        
        # 확률 분포 분석
        high_conf_odd = results_df[(results_df["odd_prob"] > 0.6) | (results_df["odd_prob"] < 0.4)]
        high_conf_under = results_df[(results_df["under_prob"] > 0.6) | (results_df["under_prob"] < 0.4)]
        
        if len(high_conf_odd) > 0:
            high_conf_odd_acc = high_conf_odd["correct_odd"].sum() / len(high_conf_odd) * 100
            f.write(f"높은 확신도 홀/짝 예측 ({len(high_conf_odd)}회): {high_conf_odd_acc:.2f}%\n")
        
        if len(high_conf_under) > 0:
            high_conf_under_acc = high_conf_under["correct_under"].sum() / len(high_conf_under) * 100
            f.write(f"높은 확신도 언더/오버 예측 ({len(high_conf_under)}회): {high_conf_under_acc:.2f}%\n")
        
        f.write("\n" + "=" * 60 + "\n")
    
    print(f"✅ 요약 결과 저장: {SUMMARY_FILE}")


# =======================================================
# ✅ 메인 실행
# =======================================================
if __name__ == "__main__":
    print("🚀 Powerball 예측 시뮬레이션 시작\n")
    
    # 전체 시뮬레이션 실행
    # step=10으로 설정하면 10개마다 예측 (빠른 테스트용)
    # step=1로 설정하면 모든 데이터에 대해 예측 (정확하지만 느림)
    results_df, stats = run_simulation(step=1)
    
    # 결과 출력
    print("\n" + "=" * 60)
    print("🎯 시뮬레이션 완료!")
    print("=" * 60)
    print(f"총 예측 횟수: {stats['total']:,}회")
    print(f"홀/짝 정확도: {stats['correct_odd']/stats['total']*100:.2f}%")
    print(f"언더/오버 정확도: {stats['correct_under']/stats['total']*100:.2f}%")
    print(f"둘 다 맞춘 정확도: {stats['correct_both']/stats['total']*100:.2f}%")
    print(f"최대 연속 오류: {stats['max_error_streak']}회")
    print(f"\n📁 상세 결과: {OUTPUT_FILE}")
    print(f"📁 요약 결과: {SUMMARY_FILE}")

