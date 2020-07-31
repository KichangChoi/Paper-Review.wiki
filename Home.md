# Wide & Deep Learning for Recommender Systems

( https://arxiv.org/abs/1606.07792 )


## Introduction

Memorization은 과거 이력 데이터에서 사용 가능한 상관관계를 사용하고, 아이템이나 Feature의 동시 사용도를 학습하여 느슨하게 정의함. Memorization 기반 추천은 Topical 유저가 이미 작업을 수행한 아이템과 직접 관련이 있음
Generalization은 상관관계의 Transitivity에 기반을 두어 과거에 발생하지 않은 새로운 feature 조합을 탐색함. Generalization은 추천된 아이템의 다양성을 향상시키는 경향이 있음
Neural Network요소와 선형 모델 요소를 결합하여 training하여 하나의 모델에서 두 가지 효과를 동시에 내는 Wide & Deep Learning 프레임워크 소개함.




## Recommender System Overview
검색 시스템은 검색어와 가장 잘 매칭되는 아이템 리스트를 반환하는데, machine learning 모델과 룰 기반으로 적용됨
필터링을 하고, 랭킹을 통해 모든 아이템에 점수를 매기고 아이템간 순위를 정함
점수는 보통 P(y|x)로 나타내며, 유저 Feature, 상황 Feature, Impression Feature, 을 포함한 Feature x에 주어진 유저 액션 y의 확률



## Wide & Deep Learning


### The Wide Component
Wide Component는 일반화된 선형 모델 수식 y=wTx+b
Feature 집합은 Raw Input Features와 Transformed Feature를 포함
가장 중요한 Transformations중 하나는 Cross-Product Transformations이며 아래와 같음
k(x=i=1dxicki , cki{0,1}


### The Deep Component
Categorical Feature는 기존 input이 Feature String임
이를 저차원 Dense 실수 백터로 변환, Embedding Vector
무작위로 초기화 이후, loss를 최소화하는 방향으로 최적화
NN에 임베딩 벡터를 입력시긴다.

### Joint Training of Wide & Deep Model
Wide Component와 Deep Component를 동시에 사용하여 공통 결과를 학습함
Joint Training과 앙상블과는 차이가 있다.
앙상블은 개별 모델을 모르는채로 따로 training, 반면 Joint Traring은 모든 파라미터를 동시에 학습
각각 개별의 결정에 크게 좌우되므로 좀 더 큰 규모의 모델이 일반적으로 필요하다. 그러나 동시에 학습하면 그렇게 규모를 키우지 않아도 서로의 단점을 상쇄하는 효과를 얻을 수 있음
Deep Part는 AdaGrad를, Wide Part는 L1 Regularization을 사용하는 Follow The Regularizaed Leader 알고리즘을 사용함
	

## System Implementation

### Data Generation
한 주기내, 유저와 App Impression 데이터가 사용됨
앱 설치 유무로 1 or 0 labeling
일정 횟수 이하 설치 아이템은 필터링
Quantiles로 나눈 누적분포함수에 매핑하여 [0, 1]로 정규화 됨.
i번째 분위수 에서의 i-1nq-1

### Model Training
Wide Component는 Impression 앱과 유저가 설치한 앱의 Cross-Product Transformations으로 구성
Deep Component는 32차원 임베딩 벡터를 Categorical Feature 학습
임베딩을 붙여서 1200차원의 Dense한 벡터 추출
연결된 벡터는 3개의 ReLU layer와 Logistic Output layer로 들어감
5천억개 이상의 샘플로 훈련

매번 모델을 갱신해야하지만, whole 트레이닝은 비용이 많이듦
이를 해결하기위해 이전 선형모델 가중치와 임베딩으로 init하는 Warm Starting 구현

### Model Serving
서버는 앱 검색 시스템과 앱에 점수를 매긴 유저 Feature로 부터 후보 집합을 받음
앱 후보들은 scoring하고 이 순서로 노출
10ms내에 서빙하기위해 작게 나눈 배치를 병렬로 실행하여 성능 최적화


## Experiment Results
효과를 평가하기 위해 두가지 측면에서 시스템을 평가함

### App Acquisitions
3주 동안 A/B Testing 수행
대조군은 1% 유저 무작위 선출, Wide-Only 로지스틱 회귀 모델을 사용
실험군은 동일한 Feature 집합으로 학습한 Wide & Deep 모델 추천을 적용
기존 대비 3.9% 향상됨

### Serving Performance
트래픽이 최고점일때, 초당 천만개 이상의 앱에 점수를 매김
단일 스레딩으로 점수를 매기면 31ms가 걸림
멀티스레딩을 구현하고 배치를 분할하여 지연 시간을 14ms로 줄였다.


## Related Work
결합하는 아이디어는 Factorization Machine 같은 이전 작업에서 영감을 받았음
두 변수 사이의 상호작용을 분해하여 선형 모델에 Generalization을 추가함
우리는 Dot Products 대신 NN을 통해 상호작용을 많이 학습하여 모델능력을 확장


## Conclusion
Memorazation과 Generalization은 추천 시스템에서 모두 중요함
Wide 선형 모델은 Sparse Feature Interactions를 효과적으로 기억할 수 있으며, DNN은 저차원 임베딩을 통해 이전에 관찰되지 않은 Feature Interaction을 일반화 할 수 있음
위 모델을 대규모 상업용 Google Play추천 시스템에서 활용, 평가함
기존 only 모델들 보다 App Acquisitions가 크게 개선됨을 알 수 있음