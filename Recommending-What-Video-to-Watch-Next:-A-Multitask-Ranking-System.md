paper link : https://daiwk.github.io/assets/youtube-multitask.pdf

## 1 . Intro
유튜브의 추천시스템은 candidate generation - ranking 두 가지의 단계로 나뉘는데, 여기서는 그중에서도 랭킹 모델에 대한 내용을 다루고 있음. 랭킹 모델에서 유튜브가 집중하여 풀고있는 두 가지 문제는 아래와 같다.
 
* 최적화 대상을 잘 선택해야 함. 클릭, 시청시간 뿐만 아니라, 공유나 좋아요 표시 역시 최적화의 대상이 되어야 함
* 유저는 단순히 영상이 높은 순위에 띄워져 있기 때문에 시청할 수도 있음. 따라서 feedback loop에 빠지지 않으려면 selection bias를 효과적으로 제거하는 방법이 필요
 
objective를 잘 설정하고 기존 랭킹 상황의 bias를 제거해야함. 이번에 이 문제들에 접근한 방식은 multitask neural network 라는 방법인데, 큰 그림은 아래와 같다.

![equation](https://img1.daumcdn.net/thumb/R1280x0/?scode=mtistory2&fname=https%3A%2F%2Fblog.kakaocdn.net%2Fdn%2Feou57b%2FbtqBS7pQBVW%2FhGZu91qSCkCXWmcQG93Zq1%2Fimg.png)

이 모델은 Wide & Deep 모델에 기반하여 Multi-gate Mixture-of-Experts 구조를 적용시킨 것이라고 함. objective를 분리하여 multitask learning을 구현하는 방식임. 영상 클릭과 시청에 대한 objective와, 그 영상에 대한 선호도 objective를 분리하여 예측하기 위함이다. "다음에 뭘 시청할지"만을 objective로 하여 예측한다면, 광고나 낚시성 영상에 어그로를 끌릴 확률이 높아지기 때문이다. 그리고 여기에 shallow tower라는 것을 도입하여 추천 순위에 따른 selection bias를 조금 더 제거한다고 한다.

우선 objective를 두 개의 그룹으로 분류했는데, 첫 번째는 engagement objective이다. 유저의 클릭, 영상에 대해 어느정도의 engagement를 가지고 있는지에 관한 것이다. 두번째는 satisfaction objective로 유저가 영상을 좋아하는지, rating을 어떻게 주었는지에 관한 것이다. 이해를 돕기 위해 쉽게 설명하자면, 첫번째 task는 클릭 예측, 두번째 task는 좋아요를 누를지를 예측하는 것이다.

이 모델은 크게 두 파트로 분리되는데, 첫 번째는 bias가 없는 user utility. 그리고 두 번째는 shallow tower를 통해 올라온 estimated propensity score이다. shallow tower의 input은 selection bias이며, wide & deep 모델에서 wide의 역할을 하게 된다. wide & deep 모델에서 wide의 역할은 resorting 되거나 임베딩 되지 않은 직접적인 피처를 활용할 수 있게 하는 것이다. 이는 selection bias를 아주 강하게 반영하겠다는 것이다.

## 2. Related Works

### 2.1 Industrial Recommendation Systems
implicit 피드백은 추천시스템에서 가장 중요한 요소이다. explicit 피드백을 모으는 것은 현실적이지도 않고, 생각보다 별 쓸모도 없다. 대부분의 추천 시스템은 cadidate generation과 ranking의 stage로 분리된다. candidate generation에서는 association rule, co-occurrence 기반의 pool을 생성하거나 colaborative filtering을 사용하는 것이 가장 일반적. 그리고 ranking 단계는 learning-to-rank의 개념으로 설명할 수 있는데, 일반적으로 추천시스템은 point-wise, 검색시스템은 pair-wise나 list-wise 최적화를 사용한다. 추천시스템은 inference의 과정을 거쳐야 하기 때문에 속도 측면에서 각각의 '클릭'을 예측하는 point-wise가 효율적이고, 검색시스템은 역 인덱싱이 되어있기 때문에 성능 부담없이 pair-wise를 사용한다. candidate generation 단계에서는 분산처리와 ETL 작업을 통해 효율적으로 item pool을 생성해내야 하고, 랭킹 단계에서는 효율적인 러닝 알고리즘(ALS, FTRL...)으로 방대한 데이터를 실시간으로 모델에 업데이트하는 프로세스가 필요하다. 그래서 모델의 퀄리티와 효율성 사이에서 절충하기 가장 좋은 메커니즘은 deep neural network + point-wise 랭킹모델이라고 한다.

### 2.2 Multi-objective Learning for Recommendation Systems
다양한 유저 액션(클릭, 평가, 댓글등)으로 같은 모델을 러닝해야함. 그러나 이 다양한 액션들은 독립적인 피처가 아니므로 각각의 피처의 영향력을 함께 학습해야 할듯함.

### 2.3 Understading and Modeling Biases in Training Data
유저의 행동, 그리고 추천시스템 사이에서는 필연적으로 selection bias가 생긴다. 예를 들면 다음과 같은 상황이다. 유저가 클릭할 영상이 노출된 이유는 현재 시스템이 추천을 해주었기 때문이고, 유저는 이것을 누르며, 이 상황은 모델에 다시 학습된다. 이러한 상황을 feedback loop라고 하며, 대부분의 추천시스템이 해결해야 할 문제점이다. 이 문제에 대한 일반적인 대응법은 상위에 랭크되는 영상에 대해 모델 학습시에 가중치를 고의로 떨어뜨리는 것인데, relative work에 여러 가지 방법들을 설명해 놓았다. 모델의 input으로 rank position 정보를 입력하여 학습한 뒤, serving시에 position을 1로 고정하는 식의 트릭을 사용하는 것이다.


## 3. Problem Description
해당 논문은 후보군 추출과 랭킹 시스템 중 랭킹에 초점을 맞춘 논문임.
candidate generation, ranking 레벨로 문제를 define 하기 위해 우선적으로 고려해야 하는 요소들은 Multimodal feature space와 Scalability 라고 정의함. 
Multimodal feature space는 풍부한 컨텐츠 피처와 부족한 유저 rating정보의 간극을 메우는 것이 필요함 컨텐츠 피처로는 video 메타 데이터와 context 피처로는 유저 demography정보와 단말 정보, 시청 시간, 유저 위치등을 사용함.
Scalability는 본 논문의 배경이 수십억 유저에게 수십억 규모의 영상을 제공하는 추천 시스템이므로  serving의 용이성을 생각하지 않을 수 없음. 그러므로 후보군 추출 로직과 랭킹 로직을 분리함. 본 논문에서 다루는건 추출된 후보 영상들에 대한 scoring만임.

## 4. Model Architecture
앞서 밝힌것 처럼 유저 피드백을 engagement behavior(클릭, 시청여부등)와 satisfaction behavior(좋아요, 싫어요 등)으로 나눔. 결국 multiple objectives로 이것들을 판별하거나, 추정하는 문제임. 추천 영상들을 serving해야하는 이슈가 있기 때문에 단순한 point-wise 랭킹 모델을 선택함. 최근의 추천 시스템의 대세는 pair-wise이지만 계산 비용이 더 크므로 배제함을 알 수 있다. 각각의 objectives를 binary classification task와 regression task로 나누어 추정하고 있으며 전자의 경우 cross entropy loss, 후자의 경우 squared loss로 목적함수를 설정하였다고 밝히고 있음

expert network에 대한 수식은 아래와 같음. task k에 대한 prediction y를 추정하며 hidden layer h에 아래 n개의 expert output의 summation 값을 통과시킨 결과이다.

![equation](https://latex.codecogs.com/svg.latex?y_%7Bk%7D%3Dh%5E%7Bk%7D%5Cleft%20%28%20f%5E%7Bk%7D%5Cleft%20%28%20x%20%5Cright%20%29%20%5Cright%20%29%20%2C%20where%20f%5E%7Bk%7D%28x%29%3D%5Csum_%7Bi%3D1%7D%5E%7Bn%7Dg_%7B%28i%29%7D%5E%7Bk%7D%28x%29f_%7Bi%7D%28x%29)

여기서 x는 shared embedding input이며 g게이트를 상수로 하여 on, off를 가리게됨. g게이트는 아래와 같이 softmax function을 사용함을 밝히고 있음

![equation](https://latex.codecogs.com/svg.latex?g%5E%7Bk%7D%28x%29%3Dsoftmax%28W_%7Bg%5E%7Bk%7D%7Dx%29)

아래 그림의 오른쪽은 MMoE에 대한 그림이고 MMoE를 도입한 이유는 다음과 같다. 일반적인 multi-task learning 문제에서는 shared bottom 네트워크 모델을 사용했었는데, 만약 task간의 연관성이 낮다면 shared bottom 네트워크는 성능이 떨어질 가능성이 높다.

![equation](https://img1.daumcdn.net/thumb/R1280x0/?scode=mtistory2&fname=https%3A%2F%2Fblog.kakaocdn.net%2Fdn%2Fn9gRJ%2FbtqBUAE5rej%2Fh3KzhtCl3PGmkfOKKBlI00%2Fimg.png)

그리고 아래의 그림은 Selection bias에 대한 것인데, 결국 랭킹 score를 기준으로 정렬된 리스트에 대한 feedback을 input으로 한 모델이기 때문에 상위 랭킹 문서가 클릭될 확률이 높고, 위치에 따른 bias를 제거해야 정확한 engagement value를 구할 수 있음. 문서 랭킹과 device정보로 selection bias를 추출하고 두 logit을 합하여 engagement값으로 한다. 또한 모델이 너무 wide part에 의존하지 않게 10%의 dropout을 적용했다고 함.

![equationn](https://img1.daumcdn.net/thumb/R1280x0/?scode=mtistory2&fname=https%3A%2F%2Fblog.kakaocdn.net%2Fdn%2FcNhoso%2FbtqBVLFS8vS%2FXe2mEWHyJYVIyQkn2jHC8k%2Fimg.png)


## 5. Experiment Results
multiple objectives를 combined score로 seving한다고 언급하였지만, 오프라인 테스트 단계에서는 task별 AUC, squared error를 주로 관찰한다고 한다. 그리고 A/B 테스트와 오프라인 테스트의 결과를 종합하여 하이퍼 파라미터를 튜닝한다고 한다.
 
모델 자체의 성능에 관한 리포팅은 MMoE를 적용 한 것과 안한 것의 성능 대조, Expert utilization에 대한 시각화(Gating network distribution), wide feature(position bias)와 관련된 CTR 대조를 설명해 두었다.
MMoE가 Shared Bottom보다 성능이 더 좋다. expert가 많아 질 수록 성능이 좋아지는 것을 확인 할 수 있다. 

![equation](https://img1.daumcdn.net/thumb/R1280x0/?scode=mtistory2&fname=https%3A%2F%2Fblog.kakaocdn.net%2Fdn%2FznoQJ%2FbtqBVeuMqua%2FDaQxYup1k3tlYvQESpbZUK%2Fimg.png)