## 1. Introduction And Related Work

### 1.1 Conditionnal Computation

트레이닝 데이터와 모델 크기의 양적 확장은 딥러닝이 성공하는 과정에서의 핵심이었다. 데이터 셋이 충분하게 커지고 neural network의 파라미터가 증가함으로써 다양한 도메인에서의 모델의 예측 정확도가 만족할 만큼 상승할 수 있었다. 과거의 딥러닝 모델은 모든 학습 셋으로 부터 파라미터 피팅이 이루어지므로 모델 사이즈와 학습 데이터가 엄청나게 커진 현재 상황에서는 학습에 소모되는 비용을 고려하지 않을 수 없음
그러므로 conditional computation이 딥러닝에 도입되는 연구가 진행 되었고 gate를 딥러닝에 추가함으로서 binary 혹은 sparse한 성질을 모델에 적용하였음
아래 아이디어를 본 논문에 적용하였음
* GPU는 단순 연산에 매우 강한 모습을 보임. gate를 추가한 모델은 여기에 적합하다
* batch size가 클수록 성능이 낮아짐. 파라미터를 업데이트하는 비용이 기하급수적으로 커지기 때문이다. conditional computation은 batch size를 줄이는 효과를 가져옴
* 네트워크가 병목 되는 부분이 되곤 하는데, conditional 모델을 적용하면 네트워크 부하를 줄이는 효과를 보임
* loss 텀은 매 학습 데이터마다 모델에 반영되어야함. model quality와 load balancing과 직결되는 이슈임
* 모델 capacity를 향상함으로서 엄청나게 많은 학습 데이터를 사용하는데에 오는 부담이 큰데, conditional하므로 상대적으로 부담이 줄어 들 수 있음

![equation](http://openresearch.ai/uploads/default/original/1X/e5506ab7448eef782aea6d329effcb54687eaedf.png)

### 1.2 Our Approach: The Sparsely-Gated Mixture-of-Experts Layer

본 논문에서는 sparsely gated Mixture-of Experts Layer를 제안함. 기존 여러개의 experts를 늘어붙인 MoE모델에서 이를 gate를 추가하여 sparse combination experts만 데이터에 관여할 수 있게 함. 여기서는 언어모델과 기계번역에 적용해봄으로서 학습에 적용되는 비용을 줄임을 보여준다.(학습데이터가 많기 때문에 사용한듯)

### 1.3 Related Work on Mixture of Experts

기존 MoE 모델은 20여년 전에 소개된 모델(Jacobs et al., 1991; Jordan & Jacobs, 1994)이며 2000년대 이후부터 expert 활발하게 여러가지 버전의 MoE연구가 진행됨.
그중에서도 2013년의 연구(Eigen et al. 2013)를 바탕으로 진행하였음. two stacked MoE 모델에 gating을 적용함

## 2. The Structure of The Mixture of Experts Layer

MoE 레이어는 n개의 expert networks(E1, ... ,En)로 구성됨. gating network G를 앞에 추가함으로서 결과는 sparse n차원 벡터가 됨. MoE 모듈은 아래와 같다.

![equation](https://latex.codecogs.com/svg.latex?y%3D%5Csum_%7Bi%3D1%7D%5E%7Bn%7DG%28x%29_%7Bi%7DE_%7Bi%7D%28x%29)

게이트가 0인 경우 E를 계산할 필요가 없음. 본 실험에서는 수천개의 experts를 사용하였는데, 매 학습데이터 마다 아주 적은 수의 experts 파라미터만 업데이트하게 됨. experts의 수가 엄청 많은 모델을 적용할 경우 계층 구조로 모델링하였음. Appendix B에 상세하게 소개함

### 2.1 Gating Network

Softmax Gating:
일반적인 non-sparse gate(Jordan & Jacobs, 1994)모델은 아래와 같이 softmax를 사용하는 방법

![equation](https://latex.codecogs.com/svg.latex?G_%7B%5Csigma%20%7D%28x%29%3DSoftmax%28x%5Ccdot%20W_%7Bg%7D%29)

Noisy Top-K Gating:
여기서는 기존 softmax gate에 sparsity와 noise를 추가하는 방법을 제안함. 가우시안 noise를 텀에 추가하고 top K개의 값에만 적용함. 나머지에는 게이트 value를 0으로 한다. 이후 top K개의 expert 결과는 기존과 동일하게 softmax를 적용함

![equation](https://latex.codecogs.com/svg.latex?G%28x%29%3DSoftmax%28KeepTopK%28H%28x%29%2Ck%29%29)


![equation](https://latex.codecogs.com/svg.latex?H%28x%29_%7Bi%7D%3D%28x%5Ccdot%20W_%7Bg%7D%29_%7Bi%7D&plus;StandardNormal%28%29%5Ccdot%20Softplus%28%28x%5Ccdot%20W_%7Bnoise%7D%29_%7Bi%7D%29)

![equation](https://latex.codecogs.com/svg.latex?KeepTopK%28v%2Ck%29_%7Bi%7D%3D%5Cleft%5C%7B%5Cbegin%7Bmatrix%7D%20v_%7Bi%7D%20%26%20%5Ctextrm%7Bif%20v%20is%20in%20the%20top%20k%20elements%20of%20v.%7D%5C%5C%20-%5Cinfty%20%26%20%5Ctextrm%7Botherwise.%7D%20%5Cend%7Bmatrix%7D%5Cright.)

## 3. Addressing Performance Challenges

### 3.1 The Shrinking Batch Problem
Mixing Data Parallelism and Model Parallelism

Taking Advantage of Convolutionality

Increasing Batch Size for a Recurrent MoE


### 3.2 Network Bandwidth

## 4. Balancing Expert Utilization

![equation](https://latex.codecogs.com/svg.latex?Importance%28X%29%3D%5Csum_%7Bx%5Cin%20X%7DG%28x%29)
![equation](https://latex.codecogs.com/svg.latex?L_%7Bimportance%7D%28X%29%3Dw_%7Bimportance%7D%5Ccdot%20CV%28Importance%28X%29%29%5E%7B2%7D)


## 5. Experiments

### 5.1 1Billion Word Language Modeling Benchmark

### 5.2 100Billion Word Google News Corpus

### 5.3 Machine Translation (Single Language Pair)

### 5.4 Multilingual Machine Translation

## 6. Conclusion

