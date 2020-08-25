## 1. Introduction And Related Work

### 1.1 Conditionnal Computation

Training Data가 커짐에 따라 Capacity가 높은 Deep Learning 모델들이 성공한 것은 사실입니다. 그런데, 계속해서 Data를 키운다면, Model Capacity(Parameters) 도 같이 키워줘야하므로, 쉽게 생각하면 이 부분에 대한 고민이 필요하다는 것입니다.

기존 연구들에서, Example 별로 네트워크의 특정 부분만 사용하여 효율을 높이도록 하는 연구가 있었는데, 여기에서 아이디어를 가져왔습니다.

![equation](http://openresearch.ai/uploads/default/original/1X/e5506ab7448eef782aea6d329effcb54687eaedf.png)

### 1.2 Our Approach: The Sparsely-Gated Mixture-of-Experts Layer

### 1.3 Related Work on Mixture of Experts

## 2. The Structure of The Mixture of Experts Layer

![equation](https://latex.codecogs.com/svg.latex?y%3D%5Csum_%7Bi%3D1%7D%5E%7Bn%7DG%28x%29_%7Bi%7DE_%7Bi%7D%28x%29)

### 2.1 Gating Network

Softmax Gating:
![equation](https://latex.codecogs.com/svg.latex?G_%7B%5Csigma%20%7D%28x%29%3DSoftmax%28x%5Ccdot%20W_%7Bg%7D%29)

Noisy Top-K Gating:

![equation](https://latex.codecogs.com/svg.latex?G%28x%29%3DSoftmax%28KeepTopK%28H%28x%29%2Ck%29%29)


![equation](https://latex.codecogs.com/svg.latex?H%28x%29_%7Bi%7D%3D%28x%5Ccdot%20W_%7Bg%7D%29_%7Bi%7D&plus;StandardNormal%28%29%5Ccdot%20Softplus%28%28x%5Ccdot%20W_%7Bnoise%7D%29_%7Bi%7D%29)

![equation](https://latex.codecogs.com/svg.latex?KeepTopK%28v%2Ck%29_%7Bi%7D%3D%5Cleft%5C%7B%5Cbegin%7Bmatrix%7D%20v_%7Bi%7D%20%26%20%5Ctextrm%7Bif%20v%20is%20in%20the%20top%20k%20elements%20of%20v.%7D%5C%5C%20-%5Cinfty%20%26%20%5Ctextrm%7Botherwise.%7D%20%5Cend%7Bmatrix%7D%5Cright.)

Training the Gating Network:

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

