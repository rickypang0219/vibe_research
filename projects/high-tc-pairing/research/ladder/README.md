# 一個 plaquette 學出嘅 pair filter，可以用到幾遠？

**第一輪數值實驗 · 兩腳 Hubbard ladder · 零溫**

我哋由 ZER 嘅問題出發。如果局部四格嘅 singlet pair 有十種形狀，保留一個線性組合，仲可以重建幾多跨區域關聯？呢次只做一次 operator projection，未建立可反覆使用嘅 zipper unitary。

**主要結果**　兩個洞、$U/t=8$、$t'=0$，2×4 學到嘅一個 filter 喺 2×6 兩端保留 90.54% 嘅 singlet cumulant 平方和。同一測試用理想 d filter 得 91.62%，直接喺 2×6 重揀最佳 rank one 得 95.95%。學出嚟嘅 filter 可以跨幾何使用，但今次冇勝過簡單嘅 d 模板。

![兩個系統嘅 pair shape、正負譜、跨尺寸重建同對角跳躍測試](pair_filters.png)

## 幾何同 observable

開邊界 $2\times L$，每列兩個 sites，$L=4,6$。沿梯同橫檔 hopping $t=1$，中央切口兩條沿梯鍵可以改為 bridge。$t'$ 連相鄰列之間兩條對角線。Hamiltonian 係 $H=-\sum_{ij\sigma} t_{ij}(c^\dagger_{i\sigma}c_{j\sigma}+h.c.)+U\sum_i n_{i\uparrow}n_{i\downarrow}$，每條無向鍵只計一次。

固定 $N_\uparrow=N_\downarrow$。兩洞對應 2×4 嘅 25% 同 2×6 嘅 16.7% hole doping，跨尺寸比較同時改變咗密度。2×6 可固定同一基態改變兩個 block 嘅距離，但右 block 同邊界嘅距離亦會跟住變。

```
2×6, buffer = 2
 A           B
 0──2──·──·──2──0
 │  │  │  │  │  │
 1──3──·──·──3──1
```

左右用鏡像 local frame。A 固定喺左端。buffer = 0, 1, 2 時 B 分別佔第 3–4、4–5、5–6 列。每邊保留全部 $i\le j$ 嘅 singlets，包括四個 onsite、四個邊、兩條對角。$P_{ij}=(c_{j\downarrow}c_{i\uparrow}+c_{i\downarrow}c_{j\uparrow})/\sqrt{2(1+\delta_{ij})}$。理想模板 $d=(P_{02}+P_{13}-P_{01}-P_{23})/2$ 只用於讀出 overlap、固定整體符號同做對照。梯形冇完整正方晶格旋轉對稱，所以叫 d-like。

定義 $M_{ij,kl}=\langle P_{ij,A}^\dagger P_{kl,B}\rangle$ 同 $g_{ik}=\langle c_{i,A,\uparrow}^\dagger c_{k,B,\uparrow}\rangle$。用同一個基態嘅 g 做正常 Wick 收縮

$$
W_{ij,kl}=\frac{g_{ik}g_{jl}+g_{il}g_{jk}}{\sqrt{(1+\delta_{ij})(1+\delta_{kl})}},\qquad C=M-W.
$$

C 係四費米子 cumulant，包含所有超出正常 Wick 收縮嘅關聯，唔代表淨吸引力、實時流量或超導序。固定粒子數下 $\langle P\rangle=0$，所以一般 pair covariance 仍然係 M。兩者都有輸出。

## 投影、對照同反例

由 $C=U\Sigma V^T$ 揀最大 singular value。最佳 rank-one 比例 $f_*=\sigma_1^2/\|C\|_F^2$。對固定單位向量 w，兩端用相同鏡像 filter，$f(w)=|w^TCw|^2/\|C\|_F^2$。呢個比例係重建整個十乘十矩陣嘅平方範數，唔係量子態 fidelity、互資訊或超流比例。matched 逐個 U 喺 2×4、兩洞、無對角跳躍學習，fixed8 全程只用其中 U=8 嗰一個。冇用 2×6 微調權重，呢輪係探索性分析。

|兩洞、2×6 兩端，t′=0|最大奇異值|最佳 rank one|matched|理想 d|
|---:|---:|---:|---:|---:|
|U=2|0.03137|45.73%|20.81%|25.54%|
|U=4|0.04409|71.26%|61.06%|68.79%|
|U=6|0.04350|91.27%|83.77%|88.74%|
|U=8|0.03523|95.95%|90.54%|91.62%|
|U=12|0.02228|97.53%|94.06%|89.72%|

* **強度同集中度分得開。** U=8 半填充兩端 $\sigma_1=0.0003969$，$f_*=97.43\%$。兩洞強度約大 89 倍，集中度反而稍低。U=4 到 12 亦見到較集中但較弱嘅訊號。
* **負號有資訊。** 兩端 C 喺鏡像坐標係實對稱。U=2 最大絕對值係負本徵值 −0.03137，正本徵值 +0.02469 對應方向已經有 95.32% d overlap²。U=4 時正方向變成最強。呢個係有限矩陣排序轉換，唔可以據此判斷相變或 Josephson coupling 符號。
* **距離同邊界。** 2×6、兩洞、U=8，buffer 由 0 到 2，最佳 rank-one 比例為 43.83%、81.88%、95.95%，$\sigma_1$ 為 0.04074、0.03153、0.03523。非單調，唔適合擬合衰減指數。
* **對角跳躍。** U=8 時 fixed8 喺 $t'=-0.2t$ 保留 89.78%。U=12 時由無對角跳躍嘅 92.27% 跌至 72.12%。單一固定 filter 仍然受 Hamiltonian 影響。

## 「最重要」依賴度量

另一個問題係每單位局部 pair-removal weight 可以達到幾強關聯。用 $G_X=\langle P_X^\dagger P_X\rangle$，$A_X=(G_X+\eta\lambda_{max}(G_X)I)^{-1/2}$。對 $A_L C A_R$ 做 SVD，映回原係數 $w=A_Lu_1/\|A_Lu_1\|$。由於分子係扣除 W 嘅 cumulant，呢個加權分數可能大過 1，唔係 canonical correlation。另有用原始 M 嘅版本。

2×6、兩洞、U=8、無對角跳躍、兩端，$\eta=10^{-3}$。下表係同理想 d 嘅平方重疊。

|候選 operator|普通 SVD|加權 SVD|
|---|---:|---:|
|全部 10 個|97.81%|0.0021%|
|排除 onsite，6 個|98.06%|81.40%|
|只留四條邊|98.15%|89.78%|

全部十個 channel 時，加權首位嘅局部權重只得 0.000465，普通首位有 0.3914。加權選到嘅方向喺原始尺度只有 −0.00145 嘅 cumulant，普通首位係 +0.03523。將 regularizer 提至 0.1，加權首位又有 81.59% d overlap²。結論限於指定 operator basis 同 metric，未有唯一 intrinsic filter 嘅證據。

## 重現

由 repo root 執行。每個 script 用 uv metadata 固定依賴，唔改主專案。

```sh
uv run --script research/pair_ladder.py
uv run --script research/ladder_analysis.py
uv run --with numpy==2.5.5 --with scipy==1.18.1 --no-project python research/test_pair_ladder.py
```

48 個 Hamiltonian / 粒子數組合，78 個 block 配置。用 matrix-free Lanczos 計固定自旋投影最低兩個能量，最大 sector 有 853,776 個 states。最大基態殘差 $2.49\times10^{-12}$ 以下。所有 U=0 對照嘅 cumulant norm 小於 $5.4\times10^{-13}$。獨立四格 Fock basis 程式核對能量同完整 10×10 pair Gram matrix，亦有不同 seed 重算。

- [spectra.csv](spectra.csv) 每個配置三行，分別係 raw、wick、cumulant。Lij、Rij 係首個左右 singular vector 係數。訊號太細或首位退化時不報方向。
- [matrices.npz](matrices.npz) 由 CSV 嘅 key 加上 _raw、_wick、_cumulant、_gramL、_gramR、_single 讀取，pair 次序係 00 01 02 03 11 12 13 22 23 33。
- [transfer.csv](transfer.csv) 逐個距離嘅固定投影同 signed spectrum，只有鏡像兩端報 signed eigenvalues。
- [sensitivity.csv](sensitivity.csv) 三種 operator basis、兩種分子同五種度量設定。

**下一個可推翻測試**　用較長 ladder，固定 1/6 hole density 同距離，將兩塊一齊移離端點。比較 fixed8 同理想 d 嘅絕對振幅及重建比例，分辨邊界變形同 bulk 訊號。即使成功，仍需獨立做長距離 scaling 同 stiffness 計算，先有條件討論超導。今次冇計有限溫度、相位剛度或 $T_c$。
