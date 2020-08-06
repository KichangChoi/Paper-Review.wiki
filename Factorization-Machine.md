paper_link : ( https://www.csie.ntu.edu.tw/~b97053/paper/Rendle2010FM.pdf )

## Introduction
SVM은 머신러닝과 데이터마이닝 분야에서 인기있는 모델 중 하나이다. 그럼에도 CF와 같은 세팅에서 SVM은 중요한 모델이 아니었다. 기존 matrix factorization을 사용한 모델들이 최고의 성능을 내었다. 여기서 SVM이 Sparse한 데이터에서 non-linear상의 Hyperplane을 학습 할 수 없는지 본다.
이 논문에서 SVM과 같이 일반적인 문제에도 적용 할 수 있지만 Sparse데이터 상에서도 hyperplane을 추정할 수 있는 FM을 소개할 것이다. FM은 모든 nested 변수들의 상관관계들을 모델링에 사용하고 SVM과 같이 dense한 피처들 대신 factorizaed 피처를 사용한다. 
FM모델은 linear 시간으로 학습 될 수 있으므로 파라미터 숫자에 비례한 학습시간이 나타나는 것을 증명한다. 따라서 SVM과 달리 dual form에서의 변환은 필요하지 않아 본 모델의 파라미터들은 해를 구할 때 Support 벡터의 도움 없이 바로 예측 될 수 있다.
요약하면 FM의 장점은 아래와 같다. 
1) 매우 sparse한 데이터에서 파라미터 추정이 가능
2) 선형 Complexity를 가지므로 primal 최적화 수행이 가능
3) 어떤 종류의 실수 피처를 Input으로 받아도 잘 작동하므로, MF의 최신 모델들과 유사하게 사용할 수 있다.

## Prediction Under Sparsity
가장 일반적인 예측 문제는 실수 피처 벡터 x에서 Target domain T로 매핑하는 함수를 추정하는 것이다. 지도학습에서는 (x, y) 튜플이 쌓인 D라는 학습데이터셋이 존재한다고 가정함. 우리는 이것을 랭킹문제로 확장 할 수 있고, Scoring함수는 pairwise한 학습 데이터로부터 학습 될 수 있는데, 랭킹 관계가 비대칭적이므로 positive instance만을 사용해도 충분하다.
여기서는 매우 sparse한 상황을 다룬다. 전체 데이터보다 실제 유저가 평가한 영화 별점 점수는 훨씬 더 작은 크기이며 범주형 데이터가 많을 수록 더욱 sparse한 데이터가 된다.

영화 평점 데이터를 example로 설명하고자 한다. 아래 그림과 같다.
![](https://greeksharifa.github.io/public/img/Machine_Learning/2019-12-21-FM/01.JPG)

한 행에는 하나의 User, 하나의 Item이 들어가는 것을 확인할 수 있다. 세번째 feature는 모든 영화에 대한 평점 Matrix는 행의 합이 1이 되도록 Normalized되었다. 그리고 마지막 feature는 최근에 매긴 평점 영화를 알려준다.

## Factorization Machines
FM 모델의 equation은 아래와 같음
![](https://greeksharifa.github.io/public/img/Machine_Learning/2019-12-21-FM/02.JPG)

V는 k개의 열을 가진 matrix이며 k는 factorization의 차원을 정의하는 하이퍼파라미터이다. 2-way FM은 변수간의 단일 예측 변수와 output간의 상호작용 뿐만 아니라 pairwise한 피처 조합과 output 사이의 상호작용도 추정할 수 있음

계산적인 측면에서 보면, 앞서 확인한 방정식의 계산 복잡성은 O(kn^2)이지만, 이를 다시 변형하여 linear 모델로 만들 수 있음. pairwise 상호작용 부분은 아래와 같이 재표현 할 수 있다.

![](https://greeksharifa.github.io/public/img/Machine_Learning/2019-12-21-FM/04.JPG)
이 식은 O(kn)의 복잡도를 가진다.

앞서 확인한 것처럼, FM은 선형적으로 계산되는 모델식을 가진다. 따라서 모델 파라미터들은 Gradient Descent 방법으로 학습하는 것이 가능하다. 아래와 같이 표현할 수 있음

![](https://greeksharifa.github.io/public/img/Machine_Learning/2019-12-21-FM/05.JPG)

∑vx는 i에 독립적이기 때문에 미리 계산 할 수 있다. 그러므로 해당 Gradient는 O(1)만에 계산 할 수 있다. 그리고 희소한 모든 데이터(x, y)를 위한 업데이트는 O(kn)안에 이루어짐

## FMs vs SVMs
Summary
1) FM모델이 sparse한 상황에서 SVM보다 파라미터 추정이 잘 됨
2) SVM은 non-linear 모델이므로 dual problem으로 해를 구하는 반면 FM은 primal problem으로 해를 직접 구할 수 있다.
3) SVM은 support vector에 모델 의존도가 높지만 FM은 독립적이다 그래서 sparse한 상황에서도 좋음

## FMs vs Other Factorization Models
Summary
1) PARAFAC나 MF 같은 factorization 모델은 general 모델이 아님. 이것들은 피처 벡터가 one hot 벡터로 구성되어야 함. 그에 반해 FM은 어떠한 피처 포맷이라도 작동한다.
2) MF, PARAFAC, SVD++, PITF, FPMC와 같은 기존 factorization model의 역할을 FM은 수행할 수 있다. 역은 성립하지 못함

## Conclusion And Future Work
FM 모델은 factorized된 파라미터로 가능한 모든 interaction을 이용하여 모델링을 수행한다. 이러한 방식은 2가지 장점을 지닌다.
아무리 희소한 환경에서도 값들 사이의 상호작용을 추정할 수 있다. 또한 이는 관측되지 않은 상호작용을 일반화하는 것도 가능하게 함
학습 및 예측에 소요되는 시간이 linear 시간이고, 이에 따라 파라미터의 수도 linear한 모델임. 따라서 SGD로 최적화를 수행하는 것이 가능함