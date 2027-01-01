# libml

大型 C machine learning library，目標係將 scikit-learn + PyTorch
核心工具用純 C（只依賴 libm、double 精度）實現，俾 C 程式直接用。
分階段砌，每階段連真驗證測試。**唔係 parity 重寫**：功能子集、
API 簡化，邊界寫明喺下面。

## Phase A（2027-01-01 完成）

### Tensor + autodiff（PyTorch 風格）
- Dense tensor（最多 4 維）、NumPy 式 broadcasting 加減乘除
- Matmul、transpose、sum/mean reduction
- Activations：ReLU、sigmoid、tanh
- Losses：softmax cross-entropy（fused、數值穩定）、MSE
- Reverse-mode autodiff：matrix-level op 建圖，唔係 scalar 逐元素
- Arena 式 graph 記憶體管理（MlCtx），parameter 獨立持久

### NN + Optimizer
- Linear layer（Xavier init、bias broadcast）
- SGD（momentum）、Adam（bias correction）

### Classical ML（scikit-learn 風格）
- StandardScaler、train_test_split
- LinearRegression / Ridge（closed-form normal equations）
- LogisticRegression（full-batch GD + L2）
- KMeans（k-means++ init、Lloyd）
- PCA（Jacobi eigendecomposition）
- Metrics：accuracy、MSE、R2、confusion matrix

### 驗證（make test，3.4 秒連編譯，全 PASS）
- Gradient vs finite difference：誤差 1.2e-10（matmul+broadcast+tanh+CE）
- XOR MLP（2-8-2, Adam）：loss→0，accuracy 1.00
- SGD+momentum 線性回歸：MSE→0
- OLS 回收真係數 (2,-3,0.5) 至小數後 3 位，R2=0.99999
- Ridge 收縮行為正確
- Logistic test accuracy 1.000（scaler+split pipeline）
- KMeans purity 1.000；PCA 第一主成分解釋 99.88% 方差

## Phase B（2027-01-01 完成）

### Tree 系
- DecisionTree classifier/regressor：CART exact split search、
  gini/entropy/MSE、max_depth、min_samples_leaf、per-split
  feature subsampling
- RandomForest classifier/regressor：bootstrap、feature
  subsampling（預設 sqrt(d)／d/3）、OOB score
- GradientBoosting regressor + 二分類 classifier（log-loss、
  Newton leaf values、learning rate、row subsample）

### CV + Metrics
- KFold、stratified KFold、cross_val_score（callback）
- Precision、recall、F1、ROC-AUC（rank-based、ties 修正）、log loss

### 驗證（make test 全 PASS，含 Phase A）
- XOR quadrants：tree train acc 1.000（depth 6；depth 4 greedy
  split 會失敗，係 CART 已知弱點，唔掩飾）
- Circles 非線性：logistic acc 0.600／AUC 0.558，
  RF acc 0.946／AUC 0.995，OOB 0.961 同 test 接近
- RF 5-fold stratified CV mean 0.959
- GBM regression test R2=0.974；GBM classifier acc 0.950、AUC 0.993
- ROC-AUC 手算例子 0.75、完美分離 1.0、全 ties 0.5、隨機 0.487
- Precision/recall/F1、log loss 手算吻合；stratified fold 比例精確

## Phase C（2027-01-01 完成）

### Deep learning 層
- Conv2D（stride/padding、direct convolution）、MaxPool2D、AvgPool2D、
  Flatten/reshape、permute、batched matmul、softmax（last axis）
- Embedding（sparse grad）、LayerNorm、BatchNorm（train/eval、
  running stats、momentum）、Dropout（train/eval、seed 可重現）
- Scaled dot-product attention（causal mask）、multi-head attention、
  sinusoidal positional encoding

### 驗證（make test 全 PASS，含 Phase A+B，約 11 秒連編譯）
- Gradient vs finite difference：conv 7.1e-10、embedding 6.2e-10、
  layernorm 1.5e-9、causal attention 1.6e-10
- CNN 8x8 形狀分類（橫/直/斜線）：loss 0.796->0.001，test acc 1.000
- Tiny transformer（embedding+pos+MHA+residual+LN+head）next-token：
  loss 2.214->0.142（random 2.079）
- Dropout eval 確定性 identity、train 同 seed 同 mask；
  BatchNorm running stats 收斂到真 mean/var，eval 輸出 mean~0

## Phase E（2027-01-01 完成）：補齊五類缺口

### 1. Tensor
- exp/log/sqrt/pow（scalar + broadcasting 雙邊導數）、gather/scatter_add
  （重複 index gradient 累加）、sum/mean axis reduction（keepdim、負 axis）
- 唔相容 broadcast 回 NULL 唔 crash；76 checks，gradcheck 最大差 1.8e-8

### 2. Classical
- SVM（簡化 Platt SMO，linear/RBF，二分類）、GP regression（RBF、
  marginal likelihood 揀 hyperparameter、predictive variance）
- GMM（full covariance EM）、Naive Bayes（Gaussian/multinomial）、
  LDA/QDA、DBSCAN、Isolation forest、t-SNE（exact O(n^2)）
- 驗證：SVM XOR/circles acc 1.0、GP 95% coverage 0.98、GMM means
  誤差 0.018、QDA 喺唔同 covariance 數據 0.917 vs LDA 0.580、
  DBSCAN moons purity 1.0、t-SNE 團間/團內比 3.29
- UMAP 跳過：fuzzy simplicial set + SGD embedding 工程量大、
  驗證基準弱，t-SNE 已覆蓋細數據可視化需要

### 3. Tree 系（histogram 引擎，src/trees2.c）
- Histogram GBM（quantile binning <=256 bins）、多分類 softmax、
  NaN 方向學習（唔使 imputation）、categorical native one-vs-rest
  split（最多 128 code）、early stopping（截斷至 best round）、
  impurity + permutation feature importance
- 驗證：regression R2 0.990、3-class acc 0.987、NaN 帶 label
  acc 0.886（隨機 0.5）、categorical acc 1.0、early stopping
  best_iteration 19/500

### 4. DL
- RNN/LSTM/GRU（BPTT via autodiff unroll）、transformer encoder
  block（pre-norm）、模型序列化（LML1 binary format + version，
  load 全驗證先寫入、round-trip bit-identical）
- 驗證：gradcheck ~1e-10、LSTM 延遲記憶 eval acc 1.000、
  transformer loss 1.52->0.006
- Mixed precision 唔做：double-only 設計，CPU 無速度收益；
  GPU 唔做：零依賴定位，大規模訓練用 PyTorch 類框架

### 5. 工程
- Imputer（mean/median）、MinMaxScaler、OneHot/Ordinal encoder、
  Pipeline（imputer->scaler->logistic/RF/GBM）
- Grid/random search、Bayesian optimization（GP + EI，Branin
  搵到 0.541 vs 全局最優 0.398；8 seeds 全 <1.0）
- Python binding 擴充：SVC、GaussianProcessRegressor、
  GaussianMixture、GaussianNB/MultinomialNB、LDA/QDA、DBSCAN、
  IsolationForest、HistGradientBoosting Classifier/Regressor

## 誠實邊界（未有 / 簡化）
- Tensor：只有 double、只有 CPU、matmul/transpose 只支援 2D
  （batched matmul 只支援 3D）、無 slicing/view（reshape/permute
  係 copy）、無 sparse、無 dtype 系統
- Autodiff：無 higher-order gradient、無 checkpointing、
  graph 唔可以重用（每 iteration 重建，arena 釋放）
- NN：無 conv transpose/1D/3D、無 groupnorm、無 bidirectional/
  packed sequence、RNN 輸出組裝 O(T^2)（無 concat op 嘅代價）、
  attention 無 flash 優化（materialise T x T scores）、
  conv 係 direct convolution（無 im2col/GEMM，大圖慢）、
  無 mixed precision、無 gradient checkpointing
- Optimizer：無 lr scheduler、weight decay 要手動加 L2
- Classical：SVM 只做二分類（無 one-vs-rest wrapper）、GP 單一
  isotropic lengthscale（無 ARD）、GMM/QDA full covariance 只啱細 d、
  SVM/GP/t-SNE/DBSCAN 全部 exact O(n^2) 記憶體、無 UMAP
- Tree 系：舊 exact-split 引擎保留；histogram 引擎每 node 重建
  histogram（無 subtraction/leaf-wise），百萬行仍慢過 LightGBM；
  categorical 只做 one-vs-rest、無 colsample/monotonic/sample weight
- 無 GPU、無多線程、無 BLAS（matmul 係 naive triple loop，
  大 matrix 會慢過 PyTorch 好多）
- API 唔跟 PyTorch/sklearn 簽名，係 C 風格重新設計
- Python binding 未覆蓋：tensor/autodiff、conv/attention/embedding
  等 deep 層（C only）；ctypes 每次 call 有固定 overhead，
  細數據逐行 predict 唔划算，要 batch 入；無 pandas 支援、
  無 sklearn estimator 協議（clone/get_params）、label 要係
  0..classes-1 連續整數

## Phase D（2027-01-01 完成）

### Python binding（ctypes，sklearn 風格）
- `libml.so` + `python/libml.py`：fit/predict/predict_proba/score，
  numpy array 入出
- 覆蓋：StandardScaler、train_test_split、LinearRegression/Ridge、
  LogisticRegression、KMeans、PCA、DecisionTree、RandomForest
  （連 oob_score_）、GradientBoosting、MLPClassifier/Regressor、
  metrics（accuracy/MSE/R2/confusion/precision/recall/F1/ROC-AUC/
  log loss）、kfold_indices（stratified）、cross_val_score
- MLP 封裝喺 C 層（src/mlp.c，full-batch Adam、tanh hidden）：
  tensor API 經 ctypes 逐 op call 太繁瑣兼 overhead 大，
  一次 fit call 先係合理邊界（取捨明寫）
- 記憶體：model handle 用 __del__/close() 釋放；numpy 入口複製成
  contiguous float64/int32

### libbayes 整合示範
- `examples/libml_libbayes_pipeline.py`：libml RF out-of-fold
  confidence（AUC 0.778）-> libbayes hierarchical logistic NUTS
  校準（group intercepts 排序回收、calibration slope 1.36+-0.14）
- 誠實警告：3 組 hierarchical funnel mixing 差（rhat 1.27、
  ESS 61），示範會印 WARNING；做決策要跑長啲 chain

### 驗證（make test：C A+B+C + Python，全部 PASS）
- Python 25 項：係數回收、circles RF/GBM/MLP acc>0.9、
  regressor R2 0.86-0.99、KMeans purity、PCA、metrics 手算、
  CV mean 0.947、整合 pipeline 三項

## 之後可選方向
- matmul cache blocking / BLAS 連結、concat/slice tensor op
- UMAP、SVM 多分類、GP ARD
- Tensor/deep 層 Python binding（需要 graph 封裝設計，唔係逐 op）
- 同 prediction ledger pipeline 正式接駁（libml 特徵 -> libbayes 校準）

## 用法
    make test          # C 測試 A+B+C+E + Python 測試
    python3 examples/libml_libbayes_pipeline.py

    import sys; sys.path.insert(0, "python")
    import libml
    rf = libml.RandomForestClassifier(n_estimators=200).fit(X, y)
    print(rf.score(X_test, y_test), rf.oob_score_)
