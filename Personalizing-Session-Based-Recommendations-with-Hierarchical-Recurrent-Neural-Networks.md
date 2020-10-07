paper link : https://arxiv.org/pdf/1706.04148.pdf

## 1. Introduction

세션 기반 추천 시스템은 대부분의 온라인 서비스에서 적합하다. 최근 연구에 따르면 RNN은 세션 기반의 모델에 좋은 성능을 보이는 결과들이 나오고 있다. 반면 세션 기반 추천 시스템의 대부분의 도메인에서는 유저 식별자를 활용하지 않고 있다. 우리는 개인화가 적용된 RNN 모델을 제안하며 이때 RNN 모델은 계층적인 구조를 띈다. 2개의 데이터 셋을 통해 본 논문의 우수성을 입증하였다.

## 2. Related Work

## 3. Model

### 3.1 Session based Recurrent Neural Network

본 모델은 세션 기반 RNN 모델이다. RNN은 단일 GRU layer로 구성되며 세션 내에서 유저의 반응을 받게 된다. 모델은 세션 내 현재의 아이템을 입력값으로 받으며 출력값은 아이템 각각에 대한 점수가 된다. m번째 세션 S는 N개의 아이템의 집합이며 아래와 같이 표현할 수 있다.

![equation](https://latex.codecogs.com/svg.latex?s_{m,n}=GRU_{ses}(i_{m,n},s_{m,n-1}),&space;n&space;=&space;1,\cdots&space;,&space;N_{m}&space;-&space;1)

s_m,n은 m번째 세션에서의 n번째 스텝의 결과이다. s_m,0은 0벡터이다. i_m,n은 item 셋에 대한 one-hot 벡터가 된다.

RNN 모델의 결과는 r_m,n 이며 현재 세션에서의 다음 아이템에 대한 점수 벡터가 된다. g함수는 비선형 함수로 일반적으로 사용하는 softmax 같은 것들임

![equation](https://latex.codecogs.com/svg.latex?\hat{r}_{m,n}&space;=&space;g(s_{m,n})&space;,&space;n=1,\cdots&space;,&space;N_{m}&space;-&space;1)

학습과정에서, 정답 one-hot 벡터와 현재 모델 결과값과의 차이를 loss로 두고 iterative하게 학습을 진행한다. loss function으로 사용할만한 것이 여러가지가 있다(cross-entropy, BPR, TOP1등) 여기서는 TOP1을 사용하며 이 함수를 사용하는 이유에 대한 서술이 아래 포함되어 있음

학습 과정에서 하나의 세션을 병렬적으로 처리하는 mini-batch 방법을 사용하였다. 한 세션안에서 현재 나타난 아이템을 정답셋으로 하며 세션이 끝날때마다 hidden state는 리셋한다.

### 3.2 Personalized Session based Hierarchical Recurrent Neural Network

여기서 제안하는 HRNN 모델을 정의하는 주요한 두가지 특징이 있음. 
첫째, GRU 레이어를 추가함으로써 유저 세션내에서의 유저의 선호도를 모델간에 전달할 수 있음
둘째, 병렬 mini-batch 학습을 진행함으로써 학습 시간을 단축할 수 있음

각각의 스텝마다 전체 아이템에 대한 선호도가 모델 결과로 나타난다. 세션이 끝나면, 유저 단위 업데이트가 됨. 새로운 세션이 시작되면 히든 state는 리셋된다. 유저 단위로 M개의 세션이 존재하며, 각각의 세션은 세션에 대한 아이템 리스트가 존재함. 즉 세션 레벨로 마지막 스텝에 업데이트된 hidden state가 user-level 모델에 반영되며 이는 유저별 모든 세션에 대해 동일하게 적용되는 계층적 업데이트 구조인 것이다.

![equation](https://latex.codecogs.com/svg.latex?s_%7Bm&plus;1%2Cn%7D%20%3D%20GRU_%7Bses%7D%28i_%7Bm&plus;1%2Cn%7D%2Cs_%7Bm&plus;1%2Cn-1%7D%5B%2Cc_%7Bm%7D%5D%29%2C%20n%20%3D%201%2C%5Ccdots%20%2C%20N_%7Bm&plus;1%7D%20-%201)

Learning
여기서는 학습을 빠르게 하기 위해 mini-batch 단위 병렬 학습을 진행한다.(유저 단위로 학습한다) 동일 유저에 대한 세션을 시간순으로 정렬하며 현재 input에 대한 정답은 다음 step의 input이 된다. 유저별로 첫번째 세션의 첫번째 아이템들이 mini-batch 단위가 된다. 배치들은 세션, 유저 단위로 늘어 붙이며 세션의 seqence가 유지되는 식으로 다음 step의 input, output이 주어진다.

## 4. Experiments

### 4.1 Datasets

본 논문에서는 두가지 종류의 데이터 셋을 통한 성능 검증을 실시하였다. XING 데이터셋은 80만 유저에 대한 80일간의 구인공고 정보데이터이다. 두번째 데이터셋은 동영상 제공 사이트 데이터로, 1만 유저에 대한 60일간의 데이터이다.
유저별로 30분간 새로운 액션이 없을 경우 세션이 종료되는 것으로 세션을 정의하였음. 각각의 데이터셋에서 불필요한 이벤트는 제거하고 스무딩 처리를 함.
테스트 셋은 각 유저별 마지막 세션이며, 트레이닝 셋에서 나타나지 않은 아이템은 제거함. 

### 4.2 Baselines and Parameter Tuning

여러가지 비교군 모델을 설정했는데, Item-KNN, RNN, RNN에서 한유저에 대해서 모든 세션을 묶은 모델 등이다.
작은 모델, 큰 모델로 각각 실험을 진행했고, 작은 모델은 GRU에 100개의 hidden unit을 만들고 큰 모델은 GRU에 500개의 unit을 생성하여 진행함

### 4.3 Results

결과 테이블을 보면 큰 모델이 작은 모델보다 더 우수한 성능을 보이는 것을 알 수 있다. 대체로 hidden state를 리셋하는 방법이 두가지 데이터 셋에서 모두 우수한 성능을 보이는 것을 확인할 수 있다.(MRR(Mean Reciprocal Rank)은 랭킹 지표로 정답 아이템이 높은 순위에 위치할 수록 커진다)

## 5. Conclusions and Future Work

해당 연구에서는 기존 RNN기반 세션 모델링에서 더 나아가 유저별 개인화까지 고려한 계층 RNN 모델을 새롭게 제안함. 유저 레벨, 세션 레벨의 두단계 학습이 나누어 진행되며 각각의 세션의 마지막 이벤트 결과가 유저 레벨 학습에 반영되는 식이다. 
더 나아가, item, user 기반 피쳐 추천도 더할 예정이라고함. 여기서 제안한 HRNN 모델을 음악, 커머스, 광고 같은 다른 도메인에도 적용해보려고 한다고 함. 유저 피쳐가 중요한 커머스 같은 도메인에서는 성능이 나오지 않을까 생각된다.