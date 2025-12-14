# =======================================================
# CUDA 실제 사용 여부 확인
# =======================================================
import torch
import time

print("=" * 60)
print("🔍 CUDA 실제 사용 여부 확인")
print("=" * 60)

# CUDA 사용 가능 여부
cuda_available = torch.cuda.is_available()
print(f"✅ CUDA 사용 가능: {cuda_available}")

if cuda_available:
    print(f"🎮 GPU: {torch.cuda.get_device_name(0)}")
    
    # 간단한 연산 테스트
    print("\n🧪 연산 속도 테스트...")
    
    # CPU 테스트
    print("  CPU 테스트 중...")
    x_cpu = torch.randn(5000, 5000)
    y_cpu = torch.randn(5000, 5000)
    
    start = time.time()
    z_cpu = torch.matmul(x_cpu, y_cpu)
    cpu_time = time.time() - start
    print(f"  CPU 시간: {cpu_time:.3f}초")
    
    # CUDA 테스트
    print("  CUDA 테스트 중...")
    x_cuda = torch.randn(5000, 5000).cuda()
    y_cuda = torch.randn(5000, 5000).cuda()
    
    # 워밍업
    _ = torch.matmul(x_cuda, y_cuda)
    torch.cuda.synchronize()
    
    start = time.time()
    z_cuda = torch.matmul(x_cuda, y_cuda)
    torch.cuda.synchronize()
    cuda_time = time.time() - start
    print(f"  CUDA 시간: {cuda_time:.3f}초")
    
    speedup = cpu_time / cuda_time if cuda_time > 0 else 0
    print(f"  속도 향상: {speedup:.1f}x")
    
    # 메모리 사용량
    print(f"\n💾 GPU 메모리:")
    print(f"   할당됨: {torch.cuda.memory_allocated(0) / 1024**2:.2f} MB")
    print(f"   예약됨: {torch.cuda.memory_reserved(0) / 1024**2:.2f} MB")
    
    # simulate_predictions.py의 실제 사용 확인
    print("\n" + "=" * 60)
    print("📋 betting_simulation.py에서 실제 사용 확인")
    print("=" * 60)
    
    try:
        from simulate_predictions import DEVICE, EnsembleModel
        print(f"설정된 DEVICE: {DEVICE}")
        
        # 실제 모델이 CUDA에 올라가는지 확인
        ensemble = EnsembleModel(DEVICE)
        print(f"앙상블 모델 디바이스: {DEVICE}")
        
        # 모델의 실제 디바이스 확인
        for name, model in ensemble.models.items():
            first_param = next(model.parameters())
            actual_device = str(first_param.device)
            print(f"  {name} 모델 실제 디바이스: {actual_device}")
            if 'cuda' not in actual_device and DEVICE == 'cuda':
                print(f"    ⚠️ 경고: {name} 모델이 CPU에 있습니다!")
        
    except Exception as e:
        print(f"❌ 확인 중 오류: {e}")
        import traceback
        traceback.print_exc()

print("\n" + "=" * 60)

