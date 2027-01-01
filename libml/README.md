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

## 誠實邊界（未有 / 簡化）
- Tensor：只有 double、只有 CPU、matmul/transpose 只支援 2D
  （batched matmul 只支援 3D）、無 slicing/view（reshape/permute
  係 copy）、無 sparse、無 dtype 系統
- Autodiff：無 higher-order gradient、無 checkpointing、
  graph 唔可以重用（每 iteration 重建，arena 釋放）
- NN：無 RNN/LSTM/GRU、無 conv transpose/1D/3D、無 groupnorm、
  attention 無 flash 優化（materialise T x T scores）、
  conv 係 direct convolution（無 im2col/GEMM，大圖慢）、
  無 mixed precision、無 gradient checkpointing
- Optimizer：無 lr scheduler、weight decay 要手動加 L2
- Classical：無 SVM、naive Bayes、clustering 只有 KMeans、
  無 pipeline/grid search
- Tree 系：exact split search（無 histogram-based split，
  大數據慢過 XGBoost/LightGBM 好多）、無 categorical feature
  原生支援、無 missing value 處理、GBM 只做二分類（無多分類）、
  無 early stopping、無 feature importance 輸出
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
- matmul cache blocking / BLAS 連結、histogram tree split
- RNN/LSTM、SVM、naive Bayes、多分類 GBM、feature importance
- Tensor/deep 層 Python binding（需要 graph 封裝設計，唔係逐 op）
- 同 prediction ledger pipeline 正式接駁（libml 特徵 -> libbayes 校準）

## 用法
    make test          # C 測試 A+B+C + Python 測試
    python3 examples/libml_libbayes_pipeline.py

    import sys; sys.path.insert(0, "python")
    import libml
    rf = libml.RandomForestClassifier(n_estimators=200).fit(X, y)
    print(rf.score(X_test, y_test), rf.oob_score_)
