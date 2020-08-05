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

한 행에는 하나의 User, 하나의 Item이 들어가는 것을 확인할 수 있다. 세번째 feature는 모든 영화에 대한 평점 Matrix는 행의 합이 1이 되도록 Normalized되었다. 그리고 마지막 feature는 최근에 매긴 평점 영화를 알려준다.

## Factorization Machines


## FMs vs SVMs


## FMs vs Other Factorization Models


## Conclusion And Future Work


![equation](http://latex.codecogs.com/png.latex?s%3D%5Ctext%20%7B%20sensor%20reading%20%7D) 
![equation](http://latex.codecogs.com/gif.latex?P%28s%20%7C%20O_t%20%29%3D%5Ctext%20%7B%20Probability%20of%20a%20sensor%20reading%20value%20when%20sleep%20onset%20is%20observed%20at%20a%20time%20bin%20%7D%20t)
<img src="https://latex.codecogs.com/svg.latex?O_t=\text { Onset event at time bin } t " /> 
![equation](http://latex.codecogs.com/svg.latex?P%28s%20%7C%20O_t%20%29%3D%5Ctext%20%7B%20Probability%20of%20a%20sensor%20reading%20value%20when%20sleep%20onset%20is%20observed%20at%20a%20time%20bin%20%7D%20t)
![equation](http://latex.codecogs.com/png.latex?P%28s%20%7C%20O_t%20%29%3D%5Ctext%20%7B%20Probability%20of%20a%20sensor%20reading%20value%20when%20sleep%20onset%20is%20observed%20at%20a%20time%20bin%20%7D%20t)