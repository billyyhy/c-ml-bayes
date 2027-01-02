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

## Phase F（2027-01-01 完成）：GBM 升級到 XGBoost/LightGBM/CatBoost 級功能

Histogram 引擎（src/trees2.c）擴充，舊 API 兼容（新 config 欄位加喺尾）：

### 正則化（XGBoost 式）
- `reg_lambda`（L2，default config 1.0）、`reg_alpha`（L1 soft-threshold
  leaf）、`gamma`（min split gain）、`min_child_weight`（min hessian
  sum/child）、`max_delta_step`（clip leaf 值）
- Gain 係正則化二階 objective reduction，唔係近似
- `monotone_constraints`（-1/0/+1 per feature）：inherited output
  bounds 強制，dense grid 驗證 exactly non-decreasing（max decrease 0，
  無約束版 0.198）

### 抽樣 + 生長策略
- Row `subsample`、`colsample_bytree`、`colsample_bylevel`，同 seed
  完全可重現（predictions bitwise identical）
- Leaf-wise best-first growth（LightGBM 式，`num_leaves` 控制）+
  level-wise 保留；leaf-wise 15 leaves R2 0.9825 贏 level-wise
  depth6（48 leaves）0.9814——更少 leaf、更好 R2
- Oblivious trees（CatBoost 式，每 level 一個 shared split，complete
  tree 2^depth leaves）：R2 0.9879
- DART tree dropout：dropout 取代 shrinkage，要 `learning_rate`~1
  （lr=0.1 時 rescaled weights 飽和、R2 0.67 underfit；lr=1 R2 0.9787，
  贏 plain lr=1 嘅 0.9532）。同 early stopping 唔好一齊用（weights
  已 rescale，截斷語義唔乾淨）

### Categorical（CatBoost 式）
- Native one-vs-rest 保留；新增 ordered target encoding
  （permutation order + prior smoothing，row 嘅 encoding 永遠唔用
  自己 target——兩行同 code 測試精確驗證）
- 40 categories 測試：ordered R2 0.9701 贏 native 0.9249；
  predict 用 full-training smoothed mean，unseen code 用 prior
- Regressor + binary classifier；multiclass 自動 fallback native
- Standalone `ml_ordered_target_encode()` API

### 速度（histogram subtraction + OpenMP）
- Histogram subtraction：細 child 掃 rows、大 child = parent - 細
- 多線程：fixed row-block histogram（thread count 唔影響結果，
  1 vs 4 threads predictions bitwise identical）+ parallel
  gradient/F-update/predict。Makefile `OPENMP=1` 預設開
  （依賴 libgomp），`OPENMP=0` 純 libm；CI 用 CFLAGS override
  唔會甩 -fopenmp（OMPFLAGS 分開）。切換 OPENMP 要 make clean
- Benchmark（100k x 20、200 trees、depth6、dev VM 4 vCPU quota 受限）：
  舊引擎單線程 8.7s -> 新 level-wise 單線程 6.4s（subtraction）->
  leaf-wise31 單線程 5.2s；全線程 + `OMP_WAIT_POLICY=PASSIVE`
  level 4.8s / leaf31 4.1s。**老實警告**：預設 spin-wait policy
  喺 quota 受限容器全線程反而 10.9s（慢過單線程），要 set
  OMP_WAIT_POLICY=PASSIVE。R2 全部 0.9479-0.9550
- 重跑：`make bench_gbm && ./bench_gbm`

### 驗證（tests/test_gbm2.c，全部 PASS）
- lambda/alpha 收縮、gamma 減 split（gamma=1e9 零 split）、
  min_child_weight cap leaves、max_delta_step 精確 bound
- Leaf-wise leaf 數正確、subsample/colsample seed 可重現、
  多線程 identical、ordered encoding 無 leakage 精確值、
  oblivious complete tree、monotone exactly、DART、
  正則化防 overfit（test MSE 1.2797 -> 1.1749）

## Phase G（2027-01-01 完成）：GOSS / EFB / ONNX export

### GOSS（LightGBM Gradient-based One-Side Sampling）
- `cfg.goss=1`：每棵樹保留 `goss_top_rate`（預設 0.2）最大
  |gradient| 嘅 row，其餘 row 隨機抽 `goss_other_rate`（預設 0.1），
  抽中嘅 gradient/hessian 放大 `(1-top_rate)/other_rate` 倍令 split
  統計近似無偏。Classifier 逐 class 用自己 gradient 揀 row
- 同 `subsample<1` 互斥：C API 下 goss 開咗就忽略 subsample；
  Python binding 直接 raise ValueError
- Standalone `ml_goss_sample()` API（idx + weights）；selection 用
  quickselect O(n)，唔係 full sort——第一版 full sort 每棵樹排序
  成本食晒收益（100k rows 反而慢過全數據 5.27s vs 3.62s），改
  quickselect 後 2.51s vs 全數據 3.48s（單線程、100 trees、depth6、
  100k x 20），train R2 0.9232 vs 0.9272。用 30% rows 快約 28%；
  上限受每 round 全 n 嘅 gradient/F update 成本限制，唔係線性加速
- 測試：top rows 精確係最大 |grad|、權重精確 1 同 8（0.2/0.1）、
  seed 可重現、8k rows R2 0.9839 vs 全數據 0.9754（細樣本 GOSS
  嘅噪聲甚至有正則化效果，唔好過度解讀）

### EFB（LightGBM Exclusive Feature Bundling）
- `cfg.efb=1`：稀疏 numeric feature（nonzero 比例 <= 1/2，0 =
  absent）greedy bundling（nonzero count 大先揀），衝突率
  （candidate 同 bundle member 同時 nonzero 嘅 row 比例）
  <= `efb_max_conflict_rate`（預設 0）先入 bundle；每個 feature
  編碼入自己嘅 disjoint unit interval（offset + scaled value，
  feature 內 monotone，clip 到 fit 時 nonzero range），全 absent
  bundle = 0，NaN 喺無 member nonzero 時傳播，衝突時最低 index
  member 勝出（LightGBM 式資訊損失，衝突率有界）
- Categorical 同 monotone-constrained feature 永不 bundle；
  dense feature passthrough。Predict 透明做同一 transform；
  `ml_hist_gbm_n_bundled_features()` 報告縮減後數目；
  feature importance 仍然回 d 個（bundle gain 平均分俾 member，
  係 attribution convention 唔係量測）
- Standalone transformer `ml_efb_fit/transform`（Python：
  `ExclusiveFeatureBundling`）
- 測試：3 組 one-hot（10+8+6）+ 2 dense，26 -> 5 features，
  編碼可還原 category、interval disjoint；衝突 5% 喺 tol=0
  唔 bundle、tol=0.10 bundle；GBM R2 0.9640 vs plain 0.9679

### ONNX export（手寫 protobuf，零依賴）
- GBM：`ml_hist_gbm_export_onnx()` 輸出 ai.onnx.ml
  TreeEnsembleRegressor / TreeEnsembleClassifier（opset 3、
  ir_version 8），float32 input；numeric `<=` split、categorical
  `==` split（BRANCH_EQ）、learned missing direction
  （nodes_missing_value_tracks_true）、missing-only split
  （threshold=-inf + missing tracks true）全部有表示；
  base_values = init/init_logits，leaf weight =
  lr x tree_weight x leaf，classifier post_transform=SOFTMAX
- MLP：`ml_mlp_export_onnx()` 輸出標準 ai.onnx ops
  Gemm/Tanh[/Softmax]（opset 13），float32
- 唔支援（return -1）：EFB / ordered target encoding 模型，
  因為 preprocessing 唔喺 graph 入面——要 export 就唔好開呢兩個，
  或者喺 ONNX 外面做 transform。其他模型（SVM/GP/forest 等）
  未有 export
- 驗證：環境無 onnxruntime/onnx，所以測試用自寫 protobuf parser
  讀回檔案、模擬 TreeEnsemble/Gemm+Tanh+Softmax 語義，同 C model
  predict 對照（max diff <1e-4，float32 精度內；含 NaN +
  categorical 嘅 regressor、三分類 classifier、MLP）。
  **未經 onnxruntime 實測**——結構同語義自洽，runtime 相容性
  要喺有 onnxruntime 嘅環境再確認
- Python：`HistGradientBoosting*.export_onnx(path)`、
  `MLPClassifier/Regressor.export_onnx(path)`、`goss_sample()`

### 分散式訓練：唔做（決定記錄）
單機規模（萬至十萬行級研究數據）唔需要；分散式 histogram
all-reduce + 容錯嘅工程量同收益唔成比例，仲會引入結果唔可重現
嘅風險。真係去到百萬行以上，用 LightGBM/XGBoost 分散式版，
唔好喺呢度重造。


### 同 XGBoost/LightGBM/CatBoost 差距（老實表）
| 功能 | 呢度 | 三巨頭 |
|---|---|---|
| L1/L2/gamma/min_child_weight/max_delta | 有 | 有 |
| Subsample/colsample bytree/bylevel | 有 | 有 |
| Leaf-wise / level-wise | 有 | LightGBM/XGBoost |
| Oblivious + ordered target encoding | 有 | CatBoost |
| DART | 有（tree normalization） | XGBoost |
| Monotone constraints | 有 | 有 |
| Histogram subtraction | 有 | 有 |
| 多線程 | OpenMP，結果 thread-count 無關 | 有，更成熟調度 |
| GPU 訓練 | **無** | 有 |
| 分散式訓練 | **唔做**（單機規模唔需要，見 Phase G） | 有 |
| ONNX export | GBM TreeEnsemble + MLP（EFB/ordered encoding 模型唔得；未經 onnxruntime 實測） | 有，完整 |
| Interaction constraints | **無** | XGBoost |
| Quantile/Huber/custom objective | **無**（squared + softmax log-loss） | 有 |
| Sample weight | **無**（histogram 引擎） | 有 |
| GOSS / EFB（LightGBM） | 有（quickselect GOSS、greedy EFB） | LightGBM |
| Ordered boosting（CatBoost 全版） | **無**（只有 ordered encoding） | CatBoost |
| 百萬行速度 | 慢過（單機、double、無 cache 極致優化） | 快好多 |


## 多線程：Random Forest + CV（2027-01-01）

- **Random forest 並行**：`MlForestConfig` 尾加 `n_threads`
  （`<=0` = 全 cores，預設；`1` = 單線程；舊 positional init
  自動零填 = 預設並行）。樹與樹之間並行 build；predict/proba
  喺大 n（>=512 rows）按 rows 並行。Python
  `RandomForestClassifier/Regressor(..., n_threads=0)` 同義。
- **Bitwise 同線程數無關**：每棵樹有獨立 `MlRng`，seed 喺並行
  之前由傳入 rng 順序衍生（splitmix64 式分流），bootstrap
  sample 同 feature subsampling 都用 per-tree rng；OOB votes 同
  predict 求和按 row 內樹順序合併，浮點和順序固定。測試
  （tests/test_mt.c）：classifier + regressor 1 vs 4 vs 全 cores
  predictions/proba/OOB 全部 bitwise 一致。
- **行為改變（老實講明）**：seed 分流之後，同一 seed 嘅 forest
  同舊版單一 rng stream 嘅結果唔同；同 seed 喺任何線程數重跑
  就完全重現。舊測試嘅統計性斷言（accuracy/OOB 範圍）不受影響。
- **CV 並行**：新增 `ml_cross_val_score_mt(..., n_threads)`
  （參數放最後；`<=0` 全 cores），並行 over folds，每 fold
  獨立 train/test buffer，scores 同 mean 同單線程
  `ml_cross_val_score` bitwise 一致（mean 按 fold 順序合併）。
  **score_fn + ctx 必須 thread-safe**：唔好跨 fold 共用一個
  `MlRng`，喺 score_fn 內 seed per-fold rng；fold 內再 fit
  並行模型會 nested（OpenMP 預設唔開 nested，內層變單線程），
  建議內層 `n_threads=1` 避免 oversubscription。舊
  `ml_cross_val_score` 保留順序語意。Python `cross_val_score`
  係 Python estimator loop，唔假設 thread-safe，**唔並行**
  （docstring 講明）；要喺 Python 用多核就俾 forest
  `n_threads=0`。
- **開關**：跟 GBM 同一模式，Makefile `OPENMP=1` 預設開，
  `OPENMP=0` 純 libm（結果 bitwise 相同，只係單線程；切換要
  `make clean`）。Quota 受限容器記得
  `OMP_WAIT_POLICY=PASSIVE`，預設 spin-wait 可以慢過單線程
  （見 Phase F benchmark 警告）。
- **P/E 混合核**：全部並行 loop 用 dynamic scheduling——樹／
  fold／feature 逐個派（`dynamic,1`），row loop 以 chunk 派
  （predict/OOB/raw-scores `dynamic,64`，平價 row 更新
  `dynamic,256`），快嘅 P-core 做多啲、慢嘅 E-core 做少啲
  （例如 8P+16E 開 24 線程）。GBM histogram 係固定 8 個
  row-block＋順序 reduction，dynamic 派 block 唔改變浮點和
  順序，bitwise 保持；但該 loop 最多 8 路並行，係已知上限。
  Schedule 寫死喺 code，`OMP_SCHEDULE` 唔會覆蓋；控制線程數
  用 `n_threads`／`OMP_NUM_THREADS`。
- Benchmark（dev VM 4 cores，`OMP_WAIT_POLICY=PASSIVE`，中位數）：
  RF classifier n=20000、d=20、200 trees（unlimited depth、
  min_samples_leaf=2）1 thread 70.2s -> 4 threads 49.5s（1.42x，
  OOB 0.9206 兩邊相同）；CV k=8（n=3000、d=10、每 fold RF
  40 trees、內層單線程）1 thread 10.1s -> 4 threads 7.4s
  （1.36x，mean 0.9580 相同）。**老實警告**：dev VM CPU quota
  約 1.5 cores（純 compute spin test 4 threads 都只係 ~1.44x），
  所以呢度嘅加速已接近 quota 上限，唔代表真 4 核機器嘅
  scaling；timing variance 亦大，中位數只作量級參考。

## Sequence model Python binding（RNN/LSTM/GRU/Transformer）

- C 層 helper `src/seqmodel.c`（opaque `MlSeqModel`，同 MLP 一樣
  一次 fit call，唔逐 op 跨 ctypes）：`ml_seq_regressor_fit`
  （MSE，y 係 n x output）/ `ml_seq_classifier_fit`（softmax CE，
  y 係 0..classes-1 label），Adam mini-batch、每 epoch shuffle、
  L2（只罰 weight matrix，唔罰 bias/LN gamma-beta）、seed 完全
  可重現。`initial/final_loss` 係訓練前/後全訓練集 loss
  （dropout off）。另有 `ml_seq_model_new`（未訓練模型）、
  predict/proba/class、save/load params（LML1 格式；架構唔入檔，
  load 要同 dims，mismatch 回 -1 且模型不變）
- 架構（many-to-one，X 係 n x T x input）：recurrent 用 h_T +
  linear head（dropout>0 時訓練期 drop h_T）；transformer 用
  per-token input projection + sinusoidal positional encoding +
  n_blocks pre-norm encoder block + final LayerNorm + last-token
  head（hidden 要俾 n_heads 整除，ffn 預設 2*hidden）
- Python：`SequenceRegressor/SequenceClassifier(kind=...)` 同
  `RNN/LSTM/GRU/Transformer` + `Regressor/Classifier` 八個 class，
  X `(n,T,input)`（2D `(n,T)` 當 univariate）、predict
  `(n,output)`、classifier `predict_proba/predict/score`、
  `initial_loss_/loss_/n_params_`、`save_params/load_params/
  from_params`。所有新 ctypes 函數 argtypes+restype 齊全
  （pointer 一律 VP/DP/IP，唔俾 handle 截斷做 32-bit int）
- 驗證（tests/test_python.py，delayed-memory：第一 token
  a∈{-1,+1} 加 cue channel，之後 T-1=9 步 noise，y=[a,a/2]；
  n=192 train / 256 test、hidden 16、40 epochs）：RNN loss
  0.873->0.0002、LSTM 0.623->0.0000、GRU（dropout 0.1+L2）
  0.634->0.0009、Transformer 1.049->0.0001，test sign acc
  全部 1.000、test MSE <=0.0008；LSTMClassifier loss
  0.692->0.0002、acc 1.000；save/load predictions bitwise
  identical、架構 mismatch raise、同 seed bitwise 重現
- 邊界：單層 recurrent、無 bidirectional/packed sequence/masking、
  無 lr schedule/gradient clipping；recurrent forward 仍 materialise
  全 (n,T,hidden) stack（見 src/rnn.c），T 大時 graph 成本 O(T^2)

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
- Tree 系：舊 exact-split 引擎保留；histogram 引擎已加 subtraction/
  leaf-wise/oblivious/DART/monotone/ordered encoding（Phase F），
  但百萬行仍慢過 LightGBM/XGBoost；無 sample weight、無
  interaction constraints、無 quantile/custom objective
- 無 GPU、無 BLAS（matmul 係 naive triple loop，大 matrix 會慢過
  PyTorch 好多）；多線程有 histogram GBM、random forest、CV folds（OpenMP，可關）
- API 唔跟 PyTorch/sklearn 簽名，係 C 風格重新設計
- Python binding 未覆蓋：tensor/autodiff graph、conv/embedding 等
  deep 層 standalone op（C only；MLP 同 RNN/LSTM/GRU/Transformer
  sequence model 已用 C helper 綁好，見上）；ctypes 每次 call 有固定 overhead，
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
- Tensor graph / conv / embedding Python binding（需要 graph 封裝設計，唔係逐 op；sequence model 已綁）
- 同 prediction ledger pipeline 正式接駁（libml 特徵 -> libbayes 校準）

## 用法
    make test          # C 測試 A+B+C+E + Python 測試
    python3 examples/libml_libbayes_pipeline.py

    import sys; sys.path.insert(0, "python")
    import libml
    rf = libml.RandomForestClassifier(n_estimators=200).fit(X, y)
    print(rf.score(X_test, y_test), rf.oob_score_)

## Windows / CMake (untested on Windows)

The Makefile detects Windows/MinGW (`$(OS)`/uname) and builds
`libml.dll` + `.exe` tests without `-lm`; macOS gets `.dylib`,
Linux is unchanged. A `CMakeLists.txt` (standalone or via the
top-level c-ml-bayes one) covers MinGW/MSVC/Linux: C11, optional
OpenMP (`-DCML_OPENMP=OFF` for serial), tests via CTest. Windows
has **not been tested yet** (no Windows CI); MSYS2/MinGW is the
intended route — see the top-level README "Windows" section. The Python binding searches `.dll`/`.so`/`.dylib`, registers the DLL folder via `os.add_dll_directory`, and an OpenMP build needs `libgomp-1.dll` findable (next to the DLL or MSYS2 bin on `PATH`). Its Python test also loads libbayes, so build that first.
