# =======================================================
# ⚡ Powerball 배팅 시뮬레이션 (마틴게일 전략)
#   - 11월까지 학습, 12월 테스트
#   - 자본금 10만원
#   - 배팅: 5000 - 10000 - 15000 - 30000 - 60000
#   - 5번 연속 틀리면 파산
# =======================================================
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from datetime import datetime
import json

# 앙상블 모델 import (simulate_predictions.py에서)
from simulate_predictions import (
    EnsembleModel, fast_pattern_predict, 
    SEQ_LEN, HIDDEN_SIZE, NUM_LAYERS, DROPOUT, 
    BASE_ALPHA, BATCH_SIZE, EPOCHS, LR, DEVICE
)

DATA_FILE = "powerball_history_all.csv"
OUTPUT_FILE = "betting_simulation_results.csv"
SUMMARY_FILE = "betting_simulation_summary.txt"

# 배팅 설정 (모든 게임 배팅, 승률 기반 금액 조정)
INITIAL_CAPITAL = 100000  # 초기 자본금 10만원 (전재산)
BET_AMOUNT_LOW = 5000  # 기본 배팅 금액
BET_AMOUNT_HIGH = 10000  # 승률이 높을 때 배팅 금액
WIN_RATE_THRESHOLD_HIGH = 0.60  # 승률 60% 이상일 때 10,000원 배팅
MIN_WIN_RATE_FOR_HIGH_BET = 10  # 최소 배팅 횟수 (10회 이상 배팅 후 승률 기준 적용)
ODD_PAYOUT = 1.95  # 홀/짝 배당률 (예시, 실제 배당률에 맞게 조정)
UNDER_PAYOUT = 1.95  # 언더/오버 배당률
MAX_LOSS_RATIO = 0.20  # 최대 손실 한도 (자본금의 20% 손실 시 중단)
ENABLE_INCREMENTAL_LEARNING = True  # 테스트 중 실시간 모델 업데이트


# =======================================================
# ✅ 배팅 시뮬레이션 함수
# =======================================================
def run_betting_simulation():
    """
    11월까지 학습, 12월 테스트 배팅 시뮬레이션
    """
    print("📖 데이터 로딩 중...")
    data = pd.read_csv(DATA_FILE)
    data['date'] = pd.to_datetime(data['date'])
    
    # 11월까지 학습 데이터, 12월 첫 주(7일) 테스트 데이터 분리
    train_data = data[data['date'] < '2025-12-01'].copy()
    test_data = data[(data['date'] >= '2025-12-01') & (data['date'] < '2025-12-08')].copy()
    
    print(f"📊 학습 데이터: {len(train_data)}건 (11월까지)")
    print(f"📊 테스트 데이터: {len(test_data)}건 (12월 1일~7일, 일주일)")
    
    if len(test_data) == 0:
        print("❌ 12월 테스트 데이터가 없습니다!")
        return
    
    # 데이터 전처리
    train_data["odd_even_bin"] = (train_data["odd_even"] == "홀").astype(int)
    train_data["under_over_bin"] = (train_data["under_over"] == "언더").astype(int)
    test_data["odd_even_bin"] = (test_data["odd_even"] == "홀").astype(int)
    test_data["under_over_bin"] = (test_data["under_over"] == "언더").astype(int)
    
    train_vals1 = train_data["odd_even_bin"].values
    train_vals2 = train_data["under_over_bin"].values
    test_vals1 = test_data["odd_even_bin"].values
    test_vals2 = test_data["under_over_bin"].values
    
    # 전체 데이터 (학습용)
    all_vals1 = np.concatenate([train_vals1, test_vals1])
    all_vals2 = np.concatenate([train_vals2, test_vals2])
    
    print("\n🎯 모델 학습 시작...")
    print(f"🔧 Device: {DEVICE}")
    if torch.cuda.is_available():
        print(f"✅ CUDA 사용 가능: {torch.cuda.get_device_name(0)}")
    else:
        print("⚠️ CUDA 사용 불가, CPU 사용")
    
    # 앙상블 모델 학습 (11월까지 데이터로)
    ensemble = EnsembleModel(DEVICE)
    
    # 학습 데이터 준비 (최근 데이터만 사용하여 빠른 학습)
    batch_X = []
    batch_y1 = []
    batch_y2 = []
    
    # 정확도 향상을 위한 강화된 학습
    sample_skip = 1 if torch.cuda.is_available() else 2  # CUDA 사용 시 모든 샘플 사용
    train_start = max(0, len(train_vals1) - 6000 - SEQ_LEN)  # 더 많은 학습 데이터
    for i in range(train_start, len(train_vals1) - SEQ_LEN, sample_skip):
        X = np.column_stack([train_vals1[i:i+SEQ_LEN], train_vals2[i:i+SEQ_LEN]])
        y1 = train_vals1[i+SEQ_LEN]
        y2 = train_vals2[i+SEQ_LEN]
        batch_X.append(X)
        batch_y1.append(y1)
        batch_y2.append(y2)
    
    if len(batch_X) > 0:
        print(f"📚 학습 샘플: {len(batch_X)}개 (정확도 향상)")
        import time
        train_start_time = time.time()
        # 정확도 향상: epoch 8회 (전재산 보호를 위한 강화된 학습)
        ensemble.train_models(batch_X, batch_y1, batch_y2, epochs=8)
        train_time = time.time() - train_start_time
        print(f"✅ 모델 학습 완료 (소요 시간: {train_time:.1f}초)\n")
    else:
        print("⚠️ 학습 데이터 부족, 기본 모델 사용\n")
    
    # 배팅 시뮬레이션 시작
    print("=" * 70)
    print("💰 배팅 시뮬레이션 시작 (홀/짝만 배팅)")
    print("=" * 70)
    print(f"초기 자본금: {INITIAL_CAPITAL:,}원 (전재산)")
    print(f"배팅 전략: 모든 게임 배팅, 승률 기반 금액 조정")
    print(f"  - 승률 {WIN_RATE_THRESHOLD_HIGH*100:.0f}% 이상: {BET_AMOUNT_HIGH:,}원")
    print(f"  - 승률 {WIN_RATE_THRESHOLD_HIGH*100:.0f}% 미만: {BET_AMOUNT_LOW:,}원")
    print(f"  - 모든 게임 배팅 (스킵 없음)")
    print(f"배당률: {ODD_PAYOUT}x")
    print(f"최대 손실 한도: {MAX_LOSS_RATIO*100:.0f}% (자본금의 {MAX_LOSS_RATIO*100:.0f}% 손실 시 중단)")
    print(f"실시간 모델 업데이트: {'활성화' if ENABLE_INCREMENTAL_LEARNING else '비활성화'}\n")
    
    capital = INITIAL_CAPITAL
    initial_capital = INITIAL_CAPITAL  # 손실 한도 계산용
    total_bets = 0
    total_wins = 0
    total_losses = 0
    total_profit = 0
    consecutive_losses = 0  # 연속 손실 횟수
    
    results = []
    bankrupt = False
    
    # 테스트 데이터 순차 예측 및 배팅
    for idx in range(len(test_data)):
        test_idx = len(train_data) + idx
        
        if test_idx < SEQ_LEN:
            continue  # 예측 불가
        
        # 예측 수행 (CUDA 최적화)
        X_seq = np.column_stack([
            all_vals1[test_idx-SEQ_LEN:test_idx], 
            all_vals2[test_idx-SEQ_LEN:test_idx]
        ])
        X_tensor = torch.tensor(X_seq, dtype=torch.float32).unsqueeze(0).to(DEVICE, non_blocking=True)
        
        # 앙상블 예측
        with torch.cuda.amp.autocast() if torch.cuda.is_available() else torch.no_grad():
            prob1, prob2 = ensemble.predict(X_tensor)
        
        # 패턴 예측
        pattern_prob_odd = fast_pattern_predict(all_vals1[:test_idx])
        pattern_prob_under = fast_pattern_predict(all_vals2[:test_idx])
        
        # 하이브리드 예측 (패턴 매칭 비중 대폭 증가로 정확도 향상)
        # 전재산 보호를 위해 패턴 매칭에 더 의존 (0.35 -> 0.25)
        pattern_alpha = 0.25  # 패턴 매칭 비중 대폭 증가 (정확도 향상)
        hybrid_prob_odd = pattern_alpha * prob1 + (1 - pattern_alpha) * pattern_prob_odd
        hybrid_prob_under = pattern_alpha * prob2 + (1 - pattern_alpha) * pattern_prob_under
        
        # 여러 예측 방법의 일치 여부 확인 (정확도 향상)
        model_agree = (prob1 >= 0.5) == (pattern_prob_odd >= 0.5)
        if not model_agree:
            # 모델과 패턴이 불일치하면 더 보수적으로 (확신도 감소)
            hybrid_prob_odd = 0.5 + (hybrid_prob_odd - 0.5) * 0.7
        
        # 최근 추세 반영 (강화)
        if test_idx >= 50:
            # 단기 추세 (최근 10개)
            short_trend = np.mean(all_vals1[test_idx-10:test_idx])
            # 중기 추세 (최근 30개)
            mid_trend = np.mean(all_vals1[test_idx-30:test_idx])
            # 장기 추세 (최근 50개)
            long_trend = np.mean(all_vals1[test_idx-50:test_idx])
            # 가중 평균 (단기 > 중기 > 장기)
            recent_trend = 0.5 * short_trend + 0.3 * mid_trend + 0.2 * long_trend
            trend_weight = 0.15  # 추세 가중치 더 증가
            hybrid_prob_odd = hybrid_prob_odd * (1 - trend_weight) + recent_trend * trend_weight
        
        # 주기성 패턴 반영 (강화)
        if test_idx >= 100:
            # 최근 100개 데이터의 주기성 분석 (더 긴 기간)
            recent_100 = all_vals1[test_idx-100:test_idx]
            # 홀/짝 비율
            odd_ratio = np.mean(recent_100)
            # 균형에서 벗어나면 반대 방향으로 강하게 조정
            if odd_ratio > 0.55:  # 홀이 많으면
                hybrid_prob_odd = hybrid_prob_odd * 0.85 + 0.40 * 0.15  # 짝 확률 더 증가
            elif odd_ratio < 0.45:  # 짝이 많으면
                hybrid_prob_odd = hybrid_prob_odd * 0.85 + 0.60 * 0.15  # 홀 확률 더 증가
        
        # 확률 보정 (0.5에 가까우면 더 보수적으로) - 전재산 보호
        if abs(hybrid_prob_odd - 0.5) < 0.08:
            hybrid_prob_odd = 0.5 + (hybrid_prob_odd - 0.5) * 0.4  # 매우 보수적으로
        
        # 예측 결과
        pred_odd = "홀" if hybrid_prob_odd >= 0.5 else "짝"
        pred_under = "언더" if hybrid_prob_under >= 0.5 else "오버"
        
        # 실제 결과
        actual_odd = test_data.iloc[idx]["odd_even"]
        actual_under = test_data.iloc[idx]["under_over"]
        
        # 승률 기반 배팅 금액 결정 (모든 게임 배팅)
        if total_bets >= MIN_WIN_RATE_FOR_HIGH_BET:
            current_win_rate = total_wins / total_bets if total_bets > 0 else 0.0
            if current_win_rate >= WIN_RATE_THRESHOLD_HIGH:
                bet_amount = BET_AMOUNT_HIGH  # 승률 60% 이상: 10,000원
                bet_level = 1
            else:
                bet_amount = BET_AMOUNT_LOW  # 승률 60% 미만: 5,000원
                bet_level = 0
        else:
            # 초반에는 기본 금액으로 배팅
            bet_amount = BET_AMOUNT_LOW
            bet_level = 0
        
        # 파산 체크 1: 자본금 부족
        if capital < bet_amount:
            print(f"💸 파산! 자본금 부족 (남은 자본: {capital:,}원, 필요: {bet_amount:,}원)")
            bankrupt = True
            break
        
        # 파산 체크 2: 최대 손실 한도 초과
        current_loss_ratio = (initial_capital - capital) / initial_capital
        if current_loss_ratio >= MAX_LOSS_RATIO:
            print(f"🛑 손실 한도 도달! (손실률: {current_loss_ratio*100:.1f}%, 한도: {MAX_LOSS_RATIO*100:.0f}%)")
            bankrupt = True
            break
        
        # 배팅 실행
        capital -= bet_amount
        total_bets += 1
        
        # 결과 확인 (홀/짝만 체크)
        correct_odd = (pred_odd == actual_odd)
        
        # 실시간 모델 업데이트 (정확도 향상) - 매 100회마다 (너무 자주 하면 오히려 악화)
        if ENABLE_INCREMENTAL_LEARNING and test_idx >= SEQ_LEN + 100 and (idx + 1) % 100 == 0:
            # 최근 100개 결과로 모델 업데이트 (더 많은 데이터로 학습)
            update_start = max(SEQ_LEN, test_idx - 100)
            update_X = []
            update_y1 = []
            update_y2 = []
            for i in range(update_start, test_idx):
                X = np.column_stack([
                    all_vals1[i-SEQ_LEN:i], 
                    all_vals2[i-SEQ_LEN:i]
                ])
                y1 = all_vals1[i]
                y2 = all_vals2[i]
                update_X.append(X)
                update_y1.append(y1)
                update_y2.append(y2)
            
            if len(update_X) > 0:
                # 빠른 업데이트 (3 epoch, 조용히)
                ensemble.train_models(update_X, update_y1, update_y2, epochs=3)
        
        # 수익 계산 (홀/짝만 배팅)
        if correct_odd:
            # 승리: 홀/짝 맞춤
            payout = bet_amount * ODD_PAYOUT
            capital += payout
            profit = payout - bet_amount
            total_profit += profit
            total_wins += 1
            consecutive_losses = 0  # 연속 손실 초기화
            
            result_status = "✅ 승리"
        else:
            # 손실: 홀/짝 틀림
            profit = -bet_amount
            total_profit += profit
            total_losses += 1
            consecutive_losses += 1  # 연속 손실 증가
            
            result_status = "❌ 손실"
        
        # 결과 저장
        results.append({
            "round": test_data.iloc[idx]["round"],
            "date": test_data.iloc[idx]["date"].strftime("%Y-%m-%d"),
            "pred_odd": pred_odd,
            "actual_odd": actual_odd,
            "pred_under": pred_under,  # 참고용
            "actual_under": actual_under,  # 참고용
            "bet_amount": bet_amount,
            "bet_level": bet_level,  # 확신도에 따른 배팅 레벨
            "profit": profit,
            "capital": capital,
            "consecutive_losses": consecutive_losses,
            "correct": correct_odd,  # 홀/짝만 체크
            "status": result_status
        })
        
        # 진행 상황 출력
        if (idx + 1) % 100 == 0 or bankrupt or (idx + 1) == len(test_data):
            win_rate = (total_wins / total_bets * 100) if total_bets > 0 else 0
            loss_ratio = (initial_capital - capital) / initial_capital * 100
            print(f"[{idx+1}/{len(test_data)}] 자본: {capital:,}원 | "
                  f"승률: {win_rate:.1f}% | "
                  f"수익: {total_profit:+,}원 | "
                  f"손실률: {loss_ratio:.1f}% | "
                  f"연속손실: {consecutive_losses}회")
        
        if bankrupt:
            break
    
    # 최종 결과 저장
    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
    print(f"\n✅ 상세 결과 저장: {OUTPUT_FILE}")
    
    # 통계 요약
    save_betting_summary(results_df, capital, total_profit, total_bets, total_wins, total_losses, bankrupt)
    
    return results_df, capital, total_profit


# =======================================================
# ✅ 배팅 시뮬레이션 요약 저장
# =======================================================
def save_betting_summary(results_df, final_capital, total_profit, total_bets, total_wins, total_losses, bankrupt):
    """배팅 시뮬레이션 요약 저장"""
    with open(SUMMARY_FILE, "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write("💰 Powerball 배팅 시뮬레이션 결과\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"📅 생성 시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("-" * 70 + "\n")
        f.write("💰 자본금 현황\n")
        f.write("-" * 70 + "\n")
        f.write(f"초기 자본금: {INITIAL_CAPITAL:,}원\n")
        f.write(f"최종 자본금: {final_capital:,}원\n")
        f.write(f"총 수익/손실: {total_profit:+,}원\n")
        f.write(f"수익률: {(total_profit/INITIAL_CAPITAL*100):.2f}%\n")
        f.write(f"상태: {'💀 파산' if bankrupt else '✅ 생존'}\n\n")
        
        f.write("-" * 70 + "\n")
        f.write("📊 배팅 통계\n")
        f.write("-" * 70 + "\n")
        f.write(f"총 배팅 횟수: {total_bets}회\n")
        f.write(f"승리 횟수: {total_wins}회\n")
        f.write(f"손실 횟수: {total_losses}회\n")
        if total_bets > 0:
            f.write(f"승률: {total_wins/total_bets*100:.2f}%\n")
            f.write(f"평균 수익/배팅: {total_profit/total_bets:+,}원\n\n")
        else:
            f.write(f"승률: N/A (배팅 없음)\n")
            f.write(f"평균 수익/배팅: N/A (배팅 없음)\n\n")
        
        if len(results_df) > 0:
            f.write("-" * 70 + "\n")
            f.write("📈 구간별 통계\n")
            f.write("-" * 70 + "\n")
            
            # 10회 단위 통계
            for start in range(0, len(results_df), 10):
                end = min(start + 10, len(results_df))
                segment = results_df.iloc[start:end]
                segment_profit = segment["profit"].sum()
                segment_wins = segment["correct"].sum()
                f.write(f"  {start+1}~{end}회: 수익 {segment_profit:+,}원, 승리 {segment_wins}/10\n")
            
            f.write("\n" + "-" * 70 + "\n")
            f.write("📉 최대 연속 손실\n")
            f.write("-" * 70 + "\n")
            max_loss_streak = results_df["consecutive_losses"].max()
            f.write(f"최대 연속 손실: {max_loss_streak}회\n")
            
            f.write("\n" + "-" * 70 + "\n")
            f.write("💸 배팅 금액별 통계\n")
            f.write("-" * 70 + "\n")
            
            # 5,000원 배팅 통계
            bets_5k = results_df[results_df["bet_amount"] == BET_AMOUNT_LOW]
            if len(bets_5k) > 0:
                profit_5k = bets_5k["profit"].sum()
                wins_5k = bets_5k["correct"].sum()
                f.write(f"  {BET_AMOUNT_LOW:,}원 배팅: {len(bets_5k)}회, "
                       f"승리 {wins_5k}회 ({wins_5k/len(bets_5k)*100:.1f}%), "
                       f"수익 {profit_5k:+,}원\n")
            
            # 10,000원 배팅 통계
            bets_10k = results_df[results_df["bet_amount"] == BET_AMOUNT_HIGH]
            if len(bets_10k) > 0:
                profit_10k = bets_10k["profit"].sum()
                wins_10k = bets_10k["correct"].sum()
                f.write(f"  {BET_AMOUNT_HIGH:,}원 배팅: {len(bets_10k)}회, "
                       f"승리 {wins_10k}회 ({wins_10k/len(bets_10k)*100:.1f}%), "
                       f"수익 {profit_10k:+,}원\n")
        
        f.write("\n" + "=" * 70 + "\n")
    
    print(f"✅ 요약 결과 저장: {SUMMARY_FILE}")


# =======================================================
# ✅ 메인 실행
# =======================================================
if __name__ == "__main__":
    print("🚀 Powerball 배팅 시뮬레이션 시작\n")
    
    try:
        results_df, final_capital, total_profit = run_betting_simulation()
        
        print("\n" + "=" * 70)
        print("🎯 시뮬레이션 완료!")
        print("=" * 70)
        print(f"초기 자본금: {INITIAL_CAPITAL:,}원")
        print(f"최종 자본금: {final_capital:,}원")
        print(f"총 수익/손실: {total_profit:+,}원")
        print(f"수익률: {(total_profit/INITIAL_CAPITAL*100):.2f}%")
        print(f"\n📁 상세 결과: {OUTPUT_FILE}")
        print(f"📁 요약 결과: {SUMMARY_FILE}")
        
    except Exception as e:
        print(f"❌ 오류 발생: {e}")
        import traceback
        traceback.print_exc()

