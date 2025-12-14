# =======================================================
# CUDA 확인 스크립트
# =======================================================
import torch
import sys

print("=" * 60)
print("🔍 CUDA 상태 확인")
print("=" * 60)

# PyTorch 버전
print(f"\n📦 PyTorch 버전: {torch.__version__}")

# CUDA 사용 가능 여부
cuda_available = torch.cuda.is_available()
print(f"✅ CUDA 사용 가능: {cuda_available}")

if cuda_available:
    # CUDA 버전
    print(f"📌 CUDA 버전: {torch.version.cuda}")
    
    # GPU 개수
    gpu_count = torch.cuda.device_count()
    print(f"🎮 GPU 개수: {gpu_count}")
    
    # 각 GPU 정보
    for i in range(gpu_count):
        print(f"\n--- GPU {i} ---")
        print(f"이름: {torch.cuda.get_device_name(i)}")
        props = torch.cuda.get_device_properties(i)
        print(f"메모리: {props.total_memory / 1024**3:.2f} GB")
        print(f"컴퓨팅 능력: {props.major}.{props.minor}")
    
    # 현재 사용 중인 GPU
    if torch.cuda.is_available():
        current_device = torch.cuda.current_device()
        print(f"\n🎯 현재 사용 중인 GPU: {current_device}")
        print(f"   이름: {torch.cuda.get_device_name(current_device)}")
    
    # 간단한 테스트
    print("\n🧪 CUDA 테스트 실행 중...")
    try:
        # 간단한 텐서 연산 테스트
        x = torch.randn(1000, 1000).cuda()
        y = torch.randn(1000, 1000).cuda()
        z = torch.matmul(x, y)
        print("✅ CUDA 연산 성공!")
        print(f"   결과 텐서 크기: {z.shape}")
        print(f"   결과 텐서 디바이스: {z.device}")
        
        # 메모리 사용량
        print(f"\n💾 GPU 메모리 사용량:")
        print(f"   할당됨: {torch.cuda.memory_allocated(0) / 1024**2:.2f} MB")
        print(f"   예약됨: {torch.cuda.memory_reserved(0) / 1024**2:.2f} MB")
        
    except Exception as e:
        print(f"❌ CUDA 테스트 실패: {e}")
else:
    print("\n⚠️ CUDA를 사용할 수 없습니다.")
    print("   CPU 모드로 실행됩니다.")

# simulate_predictions.py의 DEVICE 확인
print("\n" + "=" * 60)
print("📋 simulate_predictions.py 설정 확인")
print("=" * 60)

try:
    from simulate_predictions import DEVICE, BATCH_SIZE
    print(f"설정된 DEVICE: {DEVICE}")
    print(f"설정된 BATCH_SIZE: {BATCH_SIZE}")
    
    if DEVICE == "cuda" and not cuda_available:
        print("⚠️ 경고: DEVICE가 'cuda'로 설정되어 있지만 CUDA를 사용할 수 없습니다!")
    elif DEVICE == "cuda" and cuda_available:
        print("✅ CUDA가 올바르게 설정되었습니다!")
    elif DEVICE == "cpu":
        print("ℹ️ CPU 모드로 설정되어 있습니다.")
        
except Exception as e:
    print(f"❌ import 오류: {e}")

print("\n" + "=" * 60)

