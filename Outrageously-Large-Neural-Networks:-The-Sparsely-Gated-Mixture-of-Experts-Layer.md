paper link : https://arxiv.org/pdf/1701.06538.pdf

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

요즘의 컴퓨팅 장비들은(GPU)는 batch size가 큰 데이터도 다룰수 있기 때문에 너무 많은 데이터 분할은 overhead가 될 수 있음. gating value k가 experts의 수 n보다 훨씬 작기 때문에 batch size b보다 훨씬 작은수의 bacth size로 학습된다. 이렇게 되면 비효율적이므로 batch를 가능한 크게 함으로서 이를 해소하고자 한다. batch size는 메모리에 영향을 받으므로 아래 테크닉으로 이를 해소함


### 3.1 The Shrinking Batch Problem
Mixing Data Parallelism and Model Parallelism

논문에서는 distributed node 모델 기법을 제안하고 있음. MoE layer 카피를 여러개 만들어 다른 노드로 분산 시키고 MoE layer 외의 다른 부분은 shared 카피를 진행함. 모델이 d device에 분산되어 있고, 각각의 디바이스로 b batch size를 처리할 수 있을때, 각각의 experts는 kdb/n 배치 사이즈를 처리하게 됨. 충분히 큰 d를 세팅하면 batch size를 충분히 크게 할 수 있음

Taking Advantage of Convolutionality

언어모델에서는 이전 시간의 학습이 끝나기를 기다리는 과정이 있기 때문에(gate로 인해) 여러 시간의 누적치를 한번에 큰 사이즈의 batch로 학습하는 효과를 얻을 수 있음. 결과적으로는 MoE학습시에 batch size가 더 커지는 효과를 얻을 수 있음

Increasing Batch Size for a Recurrent MoE

MoE의 recurrently한 성질 덕분에 LSTM이나 다른 RNN 모델 노드를 MoE로 대신 사용할 수 있게됨. 이는 batch size를 효율적으로 늘릴 수 있는 효과를 얻게되어 더욱 효율적인 학습이 가능해진다.

## 4. Balancing Expert Utilization

아주 소수의 Expert들에만 weight가 몰리는 현상이 있고, 학습 과정에서 초반에 gating이 열린 expert들이 더 빠르게 학습되는 문제점이 발생할 수 있음. 따라서 추가적인 loss를 넣어 밸런싱을 하는 방법을 사용함. 이에 대한 수식은 아래와 같다.

![equation](https://latex.codecogs.com/svg.latex?Importance%28X%29%3D%5Csum_%7Bx%5Cin%20X%7DG%28x%29)
![equation](https://latex.codecogs.com/svg.latex?L_%7Bimportance%7D%28X%29%3Dw_%7Bimportance%7D%5Ccdot%20CV%28Importance%28X%29%29%5E%7B2%7D)

CV는 Coefficient Variantion이고 각 Expert들이 유사한 수준으로 Weight를 갖도록 밸런싱해주는 역할을 함. 적은 example에 큰 weight를 갖는 것과 많은 example에 작은 weight를 갖는 것은 큰 차이가 없으므로 텀을 추가하는 방법을 사용

## 5. Experiments

### 5.1 1Billion Word Language Modeling Benchmark
뉴스 기사에서 추출한 10억개 word셋(Chelba et al., 2013)
기존 LSTM layer가 좋은 성능을 보였으며 MoE layer로 대체하여 실험
동일한 수준의 학습을 진행했을때, perplexity가 LSTM 대비 10이상 작아졌음

![equation](http://openresearch.ai/uploads/default/original/1X/7cc198c650d6fcd194fb7b82493e7dc472b69bb1.png)

아래 표를 보면 perplexity도 좋아지고 학습 효율도 크게 향상된 것을 확인 할 수 있음. Expert의 수가 늘어날 수록 Perplexity가 좋아지고, 파라미터의 수는 기존 LSTM 보다 엄청나게 증가하지만, operation수는 비슷한 수준으로 유지되는 것을 확인 할 수 있음. sparsity가 높게 모델을 설정했기 때문..

![equation](http://openresearch.ai/uploads/default/original/1X/7296bbdfe55bac7ad41b5914bcb7f492a81167e7.png)

### 5.2 100Billion Word Google News Corpus
### 5.3 Machine Translation (Single Language Pair)
### 5.4 Multilingual Machine Translation

## 6. Conclusion

deep neural network에 conditional을 효과적으로 추가한 기법임. 알고리즘에 엔지니어링 솔루션(메모리 분산같은..)도 같이 제시해주었음. training data가 너무나 많은 언어 모델에 적합한 방법으로 보인다. 데이터 셋을 왕창 늘려고 부담없이 모델 사이즈를 늘릴 수 있는 큰 장점이 있음