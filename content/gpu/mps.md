+++
date = '2026-04-30T10:12:45+09:00'
title = '3. MPS (Multi-Process Service)'
weight = 3
tags = ["GPU", "NVIDIA", "MIG", "Multi-instance GPU"]
categories = ["GPU", "NVIDA", "CUDA"]
+++


# **3. MPS (Multi-Process Service)**

Reference : https://docs.nvidia.com/deploy/mps/index.html <br>
Refrence : https://developer.download.nvidia.com/compute/DevZone/C/html_x64/6_Advanced/simpleHyperQ/doc/HyperQ.pdf

<img src="/images/gpu/ms_mps_mig.png" alt="ms_mps_mig" style="width:90%; background-color:white;" />

- MS 와 MPS, MIG 간의 차이는 위 그림과 같고, 아래 그림은 Volta MPS부터 동작하는 도식화인데, 최신 GPU는 오른쪽 그림고 같다고 이해하자



<img src="/images/gpu/volta_mps.png" alt="volta_mps" style="width:90%; background-color:white;" />

## **MPS (Multi-Process Service)**

MPS는 CUDA API에 호환되는(binary-compatible) client-server runtime 구현체 이다.<br>
MPS의 runtime architecture는 CUDA application이 GPU의 Hyper-Q를 활용하도록 구현되었다. <br>
다음 3개로 구성되어 있다

- Control Daemon Process : Client 와 server 와 연결관리하면서  server의 start/stop을 하는 daemon process
- Client Runtime : CUDA Driver Linary에 built in 되어 있는 것으로, CUDA Application이 mps를 쓰기 위해 필요 <br>
각 CUDA 프로세스 안에서 MPS 서버로 요청을 보내는 인터페이스
- Server Process : client 요청들을 모아서 GPU에 전달하는 (+동시수행을 요청하는) process

Hyper-Q : 란 어쩌구 저쩌고?~~


- `Client`:  MPS에서 `client` 는 GPU를 사용하려는 각각의 process 라고 생각하자
- `Server` : 는 MPS Server로 중간에 다 합쳐주는 역할 

```
[CUDA Process A]  → client A
[CUDA Process B]  → client B
[CUDA Process C]  → client C
        ↓
        [MPS Server]
        ↓
        GPU
```
## **MPS 장점**

- GPU Utilization  
  : single process는 GPU의 compute 및 memory bandwidth를 충분히 활용하지 못할 수 있음 →  
    MPS는 여러 process의 kernel과 memcopy를 overlap하여 utilization 향상

- GPU Context Storage 감소  
  : 각 CUDA process가 별도의 GPU context 및 scheduling resource를 생성하는 대신,  
    MPS는 이를 공유하여 중복된 resource 사용을 줄임

- GPU Context Switching 감소  
  : process별로 context를 교체할 필요 없이 하나의 scheduling resource를 공유하므로  
    context switching overhead 감소



https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/green-contexts.html?utm_source=chatgpt.com