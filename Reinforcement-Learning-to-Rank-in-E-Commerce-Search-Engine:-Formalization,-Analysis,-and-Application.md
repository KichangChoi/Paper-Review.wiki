paper link : https://arxiv.org/pdf/1803.00710.pdf

## 1. Introduction

Amazon, eBay, TaoBao 같은 이커머스 공룡들을 서비스하기 위해선 stable, fascinating한 방법이 필요하다. 이커머스 서비스에서 상품 검색은 플랫폼의 토대가 되는 중요한 부분이며 상품에 대한 정보까지 함께 제공하는 창이다. 
여기서는 대규모 아이템에 대한 랭킹 시스템에 초점을 맞춘다. 일반적으로 검색 엔진은 몇가지 단계를 거쳐 아이템에 대한 스코어링을 진행하는데 그 단계는 아래와 같다.

1. 유저가 검색 창에 쿼리를 입력
2. 검색 엔진은 쿼리와 연관이 있는 아이템에 대한 랭킹을 매기고 top K개의 아이템을 보여준다.
3. 유저는 아이템을 선택하거나 페이지를 넘기거나 하는 액션을 수행한다.
4. 페이지를 넘길 경우, 검색 엔진은 남은 아이템에서 rerank를 수행하여 top K개의 아이템을 보여준다.

위 4단계는 유저가 물건을 사는동안 반복되며, 완전히 나가 세션을 종료할때 까지 지속됨. 
검색 세션은 유저의 취향에 맞는 아이템을 유저에게 보여주어야 하며 이를 위해 기존 machine learning과 information retrieval의 결합이 연구 되고 있음. learning to rank(LTR) 이라고 지칭하며, 랭킹 함수는 데이터를 통해 학습된다.

논문에서는 sequential한 랭킹 상황에 대해서 강화학습을 적용한 랭킹 정책을 제안함.
* search session markov decision process(이후 SSMDP)를 정의했으며 이를 통해 다중 단계 랭킹 문제를 해결하였음.  
* 여기서는 강화학습을 통해 학습된 process를 제공하는 것이 session내에서 연관이 있음을 증명하였음
* Deterministic Policy Gradient with Full Backup Estimation(DPG-FBE)를 제안하며 이는 reward의 과한 분산과 unbalcing을 제어하는데 사용됨
* 이 모델은 online LTR 대비 40%의 성능 향상을 보이며 30%의 시뮬레이션 상 매출 신장을 보였음

## 2. Backgrounnd

## 3. Problem Formulation

검색 결과 페이지는 유저 요청에 의해 노출 되고 이를 제공한 랭킹 액션은 multi-step decision-making 문제로 정의할 수 있음. 유저가 쿼리를 입력하고 검색 결과가 노출되고, 다음 페이지를 확인하고 n번째 페이지까지 이런 액션을 반복하며 이후 물건을 구입하거나 세션을 종료하는 액션이 반복됨. 이런 액션을 각각 하나의 state로 정의 할 수 있음

### 3.1 search session modeling
MDP로 랭킹 문제를 정의하기 이전에 유저 환경에 대한 정보를 정의하여 이후 MDP 상에서 state와 state간의 전이에 대한 기저로 활용함

**Definition 3.1 (노출된 K개의 아이템에 대한 정의)**
k 번째 위치한 아이템을 Ik라 하면 k' >= k일 때 f(ik) > f(ik')

**Definition 3.2 (노출된 페이지에 대한 정의)**
세션 내 sequence를 t라 할때 t번째 노출된 페이지는 pt
t=0, D0=D 이며, t >= 1 이면 Dt = Dt-1 \ pt

**Definition 3.3 (노출된 페이지 히스토리에 대한 정의)**
q를 검색어라고 하자. 
최초의 page history h0 = q 이다.
t >= 1이면 ht = h t-1 u { pt }

**Definition 3.4 (아이템 구매 확률에 대한 정의)**
어떤 t 시점의 페이지 히스토리 ht 일때, b(ht)를 ht의 탐색이후에 아이템을 구입할 확률이라 하자.

**Definition 3.5 (세션 종료 확률에 대한 정의)**
어떤 t 시점의 페이지 히스토리 ht 일때, l(ht)를 ht의 탐색이후에 세션을 종료할 확률이라 하자.

**Definition 3.6 (검색 세션 탐색을 계속 이어갈 확률)**
어떤 t 시점의 페이지 히스토리 ht 일때, c(ht)를 ht의 탐색이후에 세션을 종료할 확률이라 하자.

page history h이후에 c(h) = 1 - b(h) - l(h) 이다. 최초에 검색 화면에 진입하는 시점 h0에서의 c(h0) = 1임


### 3.2 search session MDP
3.1에서 정의한 것들을 바탕으로 MDP를 정의할 수 있음. 이를 SSMDP라 칭함.

**Definition 3.7 (SSMDP)**
q를 입력 쿼리라 하자. D는 q와 연관된 모든 아이템 셋이다. 
search session MDP를 아래 튜플과 같이 정의 한다. 
M = <T, H, S, A, R, P >
T는 D의 카디널리티 / K의 올림으로 search session의 maximal decision step이 됨
H는 모든 아이템 히스토리 셋
S는 state space셋
A는 액션이며 모든 랭킹 함수를 포함한다.
R은 reward 함수
P는 state를 변환하는 함수이며 0 or 1을 원소로 가진다.
현재의 state C(h_t)에서 a 액션이 발생한 이후 state s' 에 대한 변환 함수 P는 아래와 같다.

![equation](https://latex.codecogs.com/svg.latex?P%28C%28h_%7Bt%7D%29%2C%20a%2C%20%7Bs%7D%27%29%3D%5Cleft%5C%7B%5Cbegin%7Bmatrix%7D%20b%28h_%7Bt&plus;1%7D%29%20%26%20%5Ctextrm%7Bif%20%7D%20%7Bs%7D%27%3DB%28h_%7Bt&plus;1%7D%29%5C%5C%20l%28h_%7Bt&plus;1%7D%29%20%26%20%5Ctextrm%7Bif%20%7D%20%7Bs%7D%27%3DL%28h_%7Bt&plus;1%7D%29%5C%5C%20c%28h_%7Bt&plus;1%7D%29%20%26%20%5Ctextrm%7Bif%20%7D%20%7Bs%7D%27%3DC%28h_%7Bt&plus;1%7D%29%5C%5C%200%20%26%20%5Ctextrm%7Botherwise.%7D%20%5Cend%7Bmatrix%7D%5Cright.)


## 4. Analysis of SSMDP

### 4.1 Markov property

마르코프 성질은 현재의 state가 과거의 모든 관련 정보를 유지하며 가지고 있을 수 있다는 것이다. s_t t번째 state는 그 이전 state과 action들에 대한 경험적 정보들이 누적된 결과이며 아래와 같이 표현 할 수 있음

![equation](https://latex.codecogs.com/svg.latex?Pr%28s_%7Bt%7D%7Cs_%7B0%7D%2Ca_%7B0%7D%2Cs_%7B1%7D%2Ca_%7B1%7D%2C...%2Cs_%7Bt-1%7D%2Ca_%7Bt-1%7D%29%3DPr%28s_%7Bt%7D%7Cs_%7Bt-1%7D%2Ca_%7Bt-1%7D%29)


이는 과거 전체의 sequence에 대한 계산은 필요 없고 t-1 번째 바로 이전 단계에 대한 정보만 유지하면 됨을 보여줌. 이제 SSMDP에 대한 마르코프 성질을 동일하게 정의할 수 있음. s_t' = C(h(t'))이므로 변환하고, t' 스텝에서의 history h_t'는 아래와 같이 표현 할 수 있음

![equation](https://latex.codecogs.com/svg.latex?h_%7B%7Bt%7D%27%7D%3D%28h_%7B%7Bt%7D%27-1%7D%2C%5Cpounds_%7BK%7D%28D_%7B%7Bt%7D%27-1%7D%2C%20a_%7B%7Bt%7D%27-1%7D%29%29)

L_K(D_t'-1, a_t'-1)은 액션에 의한 top K 아이템 리스트이며 위 수식에 의해 C(h_t'-1), a_t'-1의 결과와 히스토리 h_t'가 동일하다고 볼 수 있다. 따라서 SSMDP 성질을 정리하면 아래와 같음

![equation](https://latex.codecogs.com/svg.latex?%5Cbegin%7Balign*%7D%20%26%20Pr%28s_%7Bt%7D%7Cs_%7B0%7D%2Ca_%7B0%7D%2Cs_%7B1%7D%2Ca_%7B1%7D%2C...%2Cs_%7Bt-1%7D%2Ca_%7Bt-1%7D%29%20%5C%5C%20%3D%20%26%20Pr%28s_%7Bt%7D%7Cs_%7B0%7D%2Ca_%7B0%7D%2Cs_%7B1%7D%2Ca_%7B1%7D%2C...%2Cs_%7Bt-1%7D%2Ca_%7Bt-1%7D%29%20%5C%5C%20%3D%20%26%20Pr%28s_%7Bt%7D%7Cs_%7B0%7D%2Ca_%7B0%7D%2Cs_%7B1%7D%2Ca_%7B1%7D%2C...%2Cs_%7Bt-1%7D%2Ca_%7Bt-1%7D%29%20%5C%5C%20%3D%20%26%20Pr%28s_%7Bt%7D%7Ch_%7Bt-1%7D%2CC%28h_t%7B%7D%29a_%7Bt-1%7D%29%20%5C%5C%20%3D%20%26%20Pr%28s_%7Bt%7D%7CC%28h_%7Bt-1%7D%29%2Ca_%7Bt-1%7D%29%20%5C%5C%20%3D%20%26%20Pr%28s_%7Bt%7D%7Cs_%7Bt-1%7D%2Ca_%7Bt-1%7D%29%20%5Cend%7Balign*%7D)

### 4.2 Reward Function

온라인 LTR 도메인에서 유저 클릭을 일반적으로 reward로 설정하는 경우가 많음. 하지만 E-commerce의 특성상 유저 클릭보다 실제 구매까지 검색 세션이 이어지는지를 더 중요한 reward로 보았다. 유저가 h_t+1에서 물건을 구매할 확률 b(h_t+1)을 정의하고 이때 기대 구매 가격을 m(h_t+1)로 정의하여 이를 reward로 정의함. 아래 수식과 같다.

![equation](https://latex.codecogs.com/svg.latex?R%28C%28h_%7Bt%7D%29%2Ca%2C%7Bs%7D%27%29%3D%5Cleft%5C%7B%5Cbegin%7Bmatrix%7D%20m%28h_%7Bt&plus;1%7D%29%20%26%20%5Ctextrm%7Bif%20%7D%20%7Bs%7D%27%20%3D%20B%28h_%7Bt&plus;1%7D%29%2C%5C%5C%200%20%26%20%5Ctextrm%7Botherwise%2C%7D%20%5Cend%7Bmatrix%7D%5Cright.)

### 4.3 Discount Rate
일반적인 MDP에서 discount rate는 중요한 팩터이며 미래의 보상을 얼마나 중요하게 판단할것인지를 결정하는 척도이다. 이 논문에서는 이 팩터를 결정하는 과정을 통해서 검색엔진에서 강화학습 모델을 적용하여 학습하는 것이 의미 있는 방법인지를 증명하고자 한다.
state value function을 정의하고 이는 주어진 히스토리에 대한 보상에 discount rate를 곱한 값이 된다.

![equation](https://latex.codecogs.com/svg.latex?%5Cbegin%7Balign*%7D%20V_%7B%5Cgamma%20%7D%5E%7B%5Cpi%20%7D%28C_%7Bt%7D%5E%7B%5Cpi%20%7D%29%20%26%3D%20E%5E%7B%5Cpi%20%7D%5Cleft%20%5C%7B%20%5Csum_%7Bk%3D1%7D%5E%7BT-t%7D%5Cgamma%20%5E%7Bk-1%7Dr_%7Bt&plus;k%7D%7CC_%7Bt%7D%5E%7B%5Cpi%20%7D%20%5Cright%20%5C%7D%20%5C%5C%20%26%3D%20E%5E%7B%5Cpi%20%7D%5Cleft%20%5C%7B%20r_%7Bt&plus;1%7D%20&plus;%20%5Cgamma%20r_%7Bt&plus;2%7D%20&plus;%20%5Ccdots%20&plus;%20%5Cgamma%20%5E%7BT-t-1%7Dr_%7BT%7D%7CC_%7Bt%7D%5E%7B%5Cpi%20%7D%20%5Cright%20%5C%7D%20%5Cend%7Balign*%7D)


![equation](https://latex.codecogs.com/svg.latex?%5Cbegin%7Balign*%7D%20V_%7B%5Cgamma%20%7D%5E%7B%5Cpi%20%7D%28C_%7Bt%7D%5E%7B%5Cpi%20%7D%29%20%26%20%3D%20E%5E%7B%5Cpi%20%7D%5Cleft%20%5C%7B%20r_%7Bt&plus;1%7D%7CC_%7Bt%7D%5E%7B%5Cpi%20%7D%20%5Cright%20%5C%7D%20&plus;%5Cgamma%20E%5E%7B%5Cpi%20%7D%20%5Cleft%20%5C%7B%20r_%7Bt&plus;2%7D%7CC_%7Bt%7D%5E%7B%5Cpi%20%7D%20%5Cright%20%5C%7D%20&plus;%5Ccdots%20&plus;%20%5Cgamma%5E%7Bk-1%7D%20E%5E%7B%5Cpi%20%7D%20%5Cleft%20%5C%7B%20r_%7Bt&plus;k%7D%7CC_%7Bt%7D%5E%7B%5Cpi%20%7D%20%5Cright%20%5C%7D%20&plus;%5Ccdots%20&plus;%20%5Cgamma%20%5E%7BT-t-1%7DE%5E%7B%5Cpi%20%7D%20%5Cleft%20%5C%7B%20r_%7BT%7D%7CC_%7Bt%7D%5E%7B%5Cpi%20%7D%20%5Cright%20%5C%7D%5C%5C%20%26%20%3D%20%5Csum_%7Bk%3D1%7D%5E%7BT-t%7D%5Cgamma%20%5E%7Bk-1%7D%5Ctext%7BPr%7D%28C_%7Bt%7D%5E%7B%5Cpi%20%7D%20%5Crightarrow%20h_%7Bt&plus;k%7D%5E%7B%5Cpi%20%7D%29b_%7Bt&plus;k%7D%5E%7B%5Cpi%20%7Dm_%7Bt&plus;k%7D%5E%7B%5Cpi%20%7D%5C%5C%20%26%20%3D%20b_%7Bt&plus;k%7D%5E%7B%5Cpi%20%7Dm_%7Bt&plus;k%7D%5E%7B%5Cpi%20%7D%20&plus;%20%5Csum_%7Bk%3D2%7D%5E%7BT-t%7D%5Cgamma%20%5E%7Bk-1%7D%28%28%5Cprod_%7Bj%3D1%7D%5E%7Bk-1%7Dc_%7Bt&plus;j%7D%5E%7B%5Cpi%20%7D%29b_%7Bt&plus;k%7D%5E%7B%5Cpi%20%7Dm_%7Bt&plus;k%7D%5E%7B%5Cpi%20%7D%29.%20%5Cend%7Balign*%7D)

![equation](https://latex.codecogs.com/svg.latex?%5Cbegin%7Balign*%7D%20E_%7Bgmv%7D%5E%7B%5Cpi%20%7D%20%26%20%3D%20b_%7B1%7D%5E%7B%5Cpi%20%7Dm_%7B1%7D%5E%7B%5Cpi%20%7D%20&plus;%20c_%7B1%7D%5E%7B%5Cpi%20%7Db_%7B2%7D%5E%7B%5Cpi%20%7Dm_%7B2%7D%5E%7B%5Cpi%20%7D%20&plus;%20%5Ccdots%20&plus;%28%5Cprod_%7Bk%3D1%7D%5E%7BT%7Dc_%7Bk%7D%5E%7B%5Cpi%20%7D%29b_%7BT%7D%5E%7B%5Cpi%20%7Dm_%7BT%7D%5E%7B%5Cpi%20%7D%5C%5C%20%26%20%3D%20b_%7B1%7D%5E%7B%5Cpi%20%7Dm_%7B1%7D%5E%7B%5Cpi%20%7D%20&plus;%20%5Csum_%7Bk%3D2%7D%5E%7BT%7D%28%5Cprod_%7Bj%3D1%7D%5E%7Bk-1%7Dc_%7Bj%7D%5E%7B%5Cpi%20%7D%29b_%7Bk%7D%5E%7B%5Cpi%20%7Dm_%7Bk%7D%5E%7B%5Cpi%20%7D.%20%5Cend%7Balign*%7D)

검색엔진 결과와 이에 따른 세션에서 gross merchandise volumn의 기대값을 정의할 수 있고 이는 t=0에서의 state value function 과 같다. 그러므로 rate가 1보다 작으면 gmv의 기대값을 최대화 시키는 state value function과 달라지게 된다. 
그러므로 rate가 1보다 작은 MDP 환경을 검색 세션에 적용하는것이 검색엔진의 성능을 최적화 하는 방법임을 증명하였다.

## 5. Algorithm


여기서는 3장에서 정의한 SSMDP 환경에서 policy gradient 알고리즘을 사용하여 랭킹 정책을 최적화하는 방법을 제안함. 파이를 랭킹 정책이라하고 쎄타를 이 정책에 대한 파라미터라 하자. 앞에서 보상을 최대화하는 정책을 사용하는것이 SSMDP에서 검색엔진의 성능을 높이는 방법임을 증명했으므로 목적함수 J(쎄타)를 아래와 같이 정의할 수 있다.

![equation](https://latex.codecogs.com/svg.latex?J%28%5Ctheta%20%29%3DE_%7B%5Ctau%20%5Csim%20%5Crho%20%5Ctheta%20%7D%5Cleft%20%5C%7B%20R%28%5Ctau%20%29%20%5Cright%20%5C%7D%3DE_%7B%5Ctau%20%5Csim%20%5Crho%20%5Ctheta%20%7D%5Cleft%20%5C%7B%20%5Csum_%7Bt%3D0%7D%5E%7BT-1%7D%20r_%7Bt%7D%5Cright%20%5C%7D%2C.)

모든 trajectory에 대한 보상의 기대값을 최소화하는 수식이며, 이때 모델은 파라미터 쎄타에 대한 랭킹 정책이다.  REINFORCE 알고리즘에 따르면 목적함수 J(쎄타)에 대한 gradient를 아래와 같이 정리할 수 있다.

![equation](https://latex.codecogs.com/svg.latex?%5Cbigtriangledown_%7B%5Ctheta%20%7D%20J%28%5Ctheta%20%29%3DE_%7B%5Ctau%20%5Csim%20%5Crho%20%5Ctheta%20%7D%5Cleft%20%5C%7B%20%5Csum_%7Bt%3D0%7D%5E%7BT-1%7D%20%5Cbigtriangledown_%7B%5Ctheta%20%7Dlog%5Cpi%20_%7B%5Ctheta%20%7D%28s_%7Bt%7D%2Ca_%7Bt%7D%29R_%7Bt%7D%5E%7BT%7D%28%5Ctau%20%29%20%5Cright%20%5C%7D%2C)

![equation](https://latex.codecogs.com/svg.latex?%5Cbigtriangledown_%7B%5Ctheta%20%7D%20J%28%5Ctheta%20%29%3DE_%7B%5Ctau%20%5Csim%20%5Crho%20%5Ctheta%20%7D%5Cleft%20%5C%7B%20%5Csum_%7Bt%3D0%7D%5E%7BT%7D%20%5Cbigtriangledown_%7B%5Ctheta%20%7Dlog%5Cpi%20_%7B%5Ctheta%20%7D%28s_%7Bt%7D%2Ca_%7Bt%7D%29Q%5E%7B%5Cpi_%7B%5Ctheta%7D%7D%28s_%7Bt%7D%2Ca_%7Bt%7D%29%20%5Cright%20%5C%7D%2C)

여기서 랭킹정책이 deterministic 하다고 가정하면, 목적함수에 대한 gradient는 아래와 같이 재정리 할 수 있다.

![equation](https://latex.codecogs.com/svg.latex?%5Cbigtriangledown_%7B%5Ctheta%20%7D%20J%28%5Ctheta%20%29%3DE_%7B%5Ctau%20%5Csim%20%5Crho%20%5Ctheta%20%7D%5Cleft%20%5C%7B%20%5Csum_%7Bt%3D0%7D%5E%7BT-1%7D%20%5Cbigtriangledown_%7B%5Ctheta%20%7D%5Cpi%20_%7B%5Ctheta%20%7D%28s_%7Bt%7D%29%5Cbigtriangledown_%7Ba%7DQ%5E%7B%5Cpi_%7B%5Ctheta%7D%7D%28s_%7Bt%7D%2Ca%29%7C_%7Ba%3D%5Cpi_%7B%5Ctheta%7D%28s_%7Bt%7D%29%7D%20%5Cright%20%5C%7D%2C)

value func Q를 temporal difference learning에 따라서 Q^w로 근사시킬 수 있으며 이때 파라미터 w는 MSE를 최소화 시키는 방향으로 학습이 가능하다.

![equation](https://latex.codecogs.com/svg.latex?%5Cbigtriangledown_%7B%5Ctheta%20%7D%20J%28%5Ctheta%20%29%3DE_%7B%5Ctau%20%5Csim%20%5Crho%20%5Ctheta%20%7D%5Cleft%20%5C%7B%20%5Csum_%7Bt%3D0%7D%5E%7BT-1%7D%20%5Cbigtriangledown_%7B%5Ctheta%20%7D%5Cpi%20_%7B%5Ctheta%20%7D%28s_%7Bt%7D%29%5Cbigtriangledown_%7Ba%7DQ%5E%7B%5Cpi_%7B%5Ctheta%7D%7D%28s_%7Bt%7D%2Ca%29%7C_%7Ba%3D%5Cpi_%7B%5Ctheta%7D%28s_%7Bt%7D%29%7D%20%5Cright%20%5C%7D%2C)

### 5.1 The DPG-FBE Algorithm
stochastic을 하지 않고 deterministic알고리즘을 사용했음
밸류 function Q를 추정했는데 이는, 분산을 크게하고 불균등한 보상을 각 스테이트마다 주는 방식으로 학습을 진행했기 때문이다.
reward function 정의에 의해 reward는 0이거나 price m(h)로 표현할 수 있다
첫째로 보상의 분산은 높아진다. 왜냐하면  m(h) 일반적으로 넓은 범주를 가지기 때문이다.
둘째로 즉각적인 보상의 분포는 불균형적이다. 왜냐하면 구매 이벤트는 나머지 이벤트보다 훨씬 적게 일어나기 때문이다.
SSMDP도 같은 문제점이 존재하며 오직 마지막 step의 보상만 0이 아닌 양수가 될 것이다.
그러므로 Q함수를 추정하는것은 업데이트 하는 방식의 최적화가 적합하다.

벨만 equation에 따르면 state-action의 값에 의한 정책 파이는 아래와 같이 정의할 수 있다.

![equation](https://latex.codecogs.com/svg.latex?Q%5E%7B%5Cpi_%7B%5Ctheta%7D%7D%28s%2Ca%29%3D%5Csum%20_%7B%7Bs%7D%27%5Cin%20S%7DP%28s%2Ca%2C%7Bs%7D%27%29%28R%28s%2Ca%2C%7Bs%7D%27%29&plus;%5Cmax_%7B%7Ba%7D%27%7DQ%5E%7B%5Cpi_%7B%5Ctheta%7D%7D%28%7Bs%7D%27%2C%7Ba%7D%27%29%29)

오른쪽의 항은 아래와 같이 정리할 수 있다.

![equation](https://latex.codecogs.com/svg.latex?Q%5E%7B%5Cpi_%7B%5Ctheta%7D%7D%28s%2Ca%29%3Db%28%7Bh%7D%27%29m%28%7Bh%7D%27%29&plus;c%28%7Bh%7D%27%29%5Cmax_%7B%7Ba%7D%27%7DQ%5E%7B%5Cpi_%7B%5Ctheta%7D%7D%28C%28%7Bh%7D%27%29%2C%7Ba%7D%27%29%29%2C)

일반적으로 Q는 아래와 같이 목적함수로 표현 할 수 있음

![equation](https://latex.codecogs.com/svg.latex?%5Ctext%7BMSE%7D%28w%29%20%3D%20%5Cleft%20%5C%7C%20Q%5E%7Bw%7D%20-%20Q%5E%7B%5Cpi%20_%7B%5Ctheta%7D%7D%20%5Cright%20%5C%7C%5E%7B2%7D%20%3D%20%5Csum%20_%7Bs%5Cin%20S%7D%5Csum%20_%7Ba%5Cin%20A%7D%28Q%5E%7Bw%7D%28s%2Ca%29%20-%20Q%5E%7B%5Cpi%20_%7B%5Ctheta%7D%7D%28s%2Ca%29%5E%7B2%7D%29)

이를 w로 미분하면 아래와 같다.

![equation](https://latex.codecogs.com/svg.latex?%5Ctriangledown%20_%7Bw%7D%5Ctext%7BMSE%7D%28w%29%20%3D%20%5Csum%20_%7Bs%5Cin%20S%7D%5Csum%20_%7Ba%5Cin%20A%7D%28Q%5E%7B%5Cpi%20_%7B%5Ctheta%7D%7D%28s%2Ca%29%20-%20Q%5E%7Bw%7D%28s%2Ca%29%29%5Ctriangledown%20_%7Bw%7DQ%5E%7Bw%7D%28s%2Ca%29)

그러나 Q는 알 수 없기 때문에 우리는 MSE의 미분값을 정확하게 얻을 수는 없다. 따라서 아래와 같이 대략적인 값을 구하여 이 문제를 해결 할 수 있음

![equation](https://latex.codecogs.com/svg.latex?%5Csum%20_%7Bs%5Cin%20S%7D%5Csum%20_%7Ba%5Cin%20A%7D%28b%28%7Bh%7D%27%29m%28%7Bh%7D%27%29&plus;c%28%7Bh%7D%27%29%5Cmax_%7B%7Ba%7D%27%7DQ%5E%7Bw%7D%28%7Bs%7D%27%2C%7Ba%7D%27%29-Q%5E%7Bw%7D%28s%2Ca%29%29%5Ctriangledown%20_%7Bw%7DQ%5E%7Bw%7D%28s%2Ca%29.)

![equation](https://latex.codecogs.com/svg.latex?%5Ctriangle%20w%20%5Cleftarrow%20a_%7Bw%7D%5Ctriangledown%20_%7Bw%7DQ%5E%7Bw%7D%28s%2Ca%29%28b%28%7Bh%7D%27%29m%28%7Bh%7D%27%29&plus;c%28%7Bh%7D%27%29Q%5E%7Bw%7D%28%7Bs%7D%27%2C%7Ba%7D%27%29-Q%5E%7Bw%7D%28s%2Ca%29%29)

위와 같은 full backup 업데이트 방식을 사용하면 보상이나 되돌아 가는 것에 따른 샘플링 에러를 방지할 수 있다. 더욱이 샘플당 Q-learning과 같이 학습을 적용할 수 있다. 
이전 방식들과는 다르게 전체 모델과 전이 확률에 영향을 미치지 않고 구매 확률, 지속 확률, 예상 지불 금액에 대한 모델에만 영향을 끼치는 방식이다. 제시한 방식은 온,오프라인 방식으로 모두 학습을 하는것이 가능하며 이를 Deterministic Policy Gradient with Full Backup Estimation (DPG-FBE)라 한다.

![image](https://github.com/KichangChoi/Paper-Review/blob/master/7EF2002A-A4ED-44F6-91B9-1556AE98B3C5.jpg)

파라미터 세타와 w는 검색엔진과 유저 액션이 모두 끝난 이후에 한번 업데이트 된다. Exploration 그리디 방식이나 랜덤 노이즈를 가하는 방식으로 수행된다. 랭킹 정책에 특정한 모델을 가정하고 이 방법을 제안하는 것은 아니지만, 뉴럴넷 같은 비선형 모델이 더 적합하다.(state, action이 방대하므로)

## 6. Experiments
두가지 실험을 통해 알고리즘의 성능을 입증한다. 첫번째는 시뮬레이션을 통한 기존 LTR알고리즘과 제안한 DPG-FBE와의 성능 비교, 두번째는 TaoBao(상용 어플리케이션에 적용된 엔진인듯)에 적용해서 확인하는 방법

### 6.1 Simulation
아이템 통계정보와 사용자 행동을 기반으로 시뮬레이션을 진행했으며, 각 페이지당 10개의 아이템(K = 10)이며 최대 100개의 ranking state가 있음을 가정함. 아이템은 샘플링한 1000개의 의류 제품이며 유저별 사용자 행동 모델을 기반으로 각각의 액션 확률을 계산한다. 
DPG-FBE에 딥러닝을 붙인 모델을 최종적으로 검증에 사용하였음. policy와 value function을 추정하기 위해서. LTR 모델 5가지와 동일한 시뮬레이션으로 비교 검증 하였는데 더 구매량을 늘리는 결과가 나온 것을 보여준다.

## 7. Conclusions
논문에서는 E-commerce 검색 상황에서의 흐름을 강화 학습 모델에 적용시키는 방법을 제시함.첫째로 검색의 개념을 MDP에 맞추어 정의하였고, 둘째로 누적 보상량을 극대화하는 방법이 필요함을 이론적으로 입증하였음. 마지막으로 시뮬레이션 결과 기존 LTR 방법 대비 30%이상 상품 판매량이 증가하는 것을 확인 할 수 있었음