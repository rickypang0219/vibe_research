# 靜態 overlap 能否預測相位反應？

第四輪數值筆記 · 2×12 開邊界 Hubbard ladder · 零溫 · 能量單位 t

**固定 W 嗰組，Q 同外加相位源引起嘅電流一齊升。固定 Q 嗰組，Q 只升約 2%，電流卻跌約 42%。** 靜態移除配對之後嘅態重疊，單獨用嚟預測電流並不足夠。自由電子對照已經重現兩個方向。呢次量到嘅係有限系統受外源誘發嘅近接效應，未證明自發超導、超流剛度、零電阻、低耗散或高臨界溫度。

![固定局部權重及固定重疊兩個電位下嘅電流、能量差同自由電子對照](phase.png)

## 1　保持上次嘅幾何同電位

沿用[上一輪](../response/README.md)兩個組合電位，係數喺相位實驗之前已經定好。電子位能項係 $v\sum_i f_i n_i$，比較 $v/t=-0.15$ 同 $+0.15$。橫檔由 0 數到 11，A 佔 3、4，B 佔 7、8，中間兩列為 5、6。每列上下同電位。G 喺中間兩列等於 1，P 喺 A、B 等於 1/2，其餘位置各為 0。

|上輪命名|電位 f|零源局部權重 W|零源重疊 Q|
|---|---|---:|---:|
|holdW|G + 0.14927 P|+0.023%|+45.70%|
|holdQ|P − 1.0386 G|−19.88%|+2.00%|

W 係兩端配對移除權重嘅幾何平均，Q 係兩個移除態嘅正規化重疊。名稱只指零源兩端點，唔代表整段掃描或加源後保持恆定。上輪固定 N=20，χ=768。呢輪加配對源要容許 N 改變，固定偶數 parity 同總 Sz=0。每個端點先用 χ=192 算 N=18、22，取 $\mu=(E_{22}-E_{18})/4$ 令兩個零源加減配對能量代價對稱。同一端點全部相位同源強共用同一 μ。呢個設計係近似對齊粒子數，唔係各組共用同一化學勢。

## 2　兩種讀數

每個區塊用相同實數 d-like singlet $D_X^\dagger$，兩條沿梯鍵各 +1/2，兩條橫檔各 −1/2，每條 singlet 自帶 $1/\sqrt2$。喺含位能同 $-\mu N$ 嘅 Hamiltonian 加入

$$
H_s=-\eta(D_A^\dagger+e^{i\phi}D_B^\dagger+\mathrm{h.c.}).
$$

**直接粒子流。** 取 $\phi=\pi/2$、$\eta/t=0.12$、χ=256，複數 DMRG。橫切面粒子流 $j_x=(2t/\hbar)\sum_{y,\sigma}\operatorname{Im}\langle c^\dagger_{x,y,\sigma}c_{x+1,y,\sigma}\rangle$。用中間 5→6 列報數，另計 4→5、6→7 同 A、B 源注入／抽走率。五個讀數最大跨度除中央讀數低於 0.14%。平均 N 介乎 20.0119 至 20.0148。連續性係內部一致性檢查，唔係截斷誤差界。數值以 $t/\hbar$ 計，未換算安培。只直接量一個非零相位，冇假設呢個係臨界電流。

**能量差。** 另做 0 同 π，記錄含化學勢嘅基態能量 $\Omega$。定義 $K_\eta=[\Omega(\pi)-\Omega(0)]/(4\eta^2)$。若 $\Omega(\phi)=\text{const}-2\eta^2 K\cos\phi+O(\eta^4)$，則 $j(\pi/2)=4\eta^2 K/\hbar+O(\eta^4)$。兩個讀數可對照，有限源強、不同 χ 下唔要求完全重合。K_derivative 用 $\partial_\eta[\Omega(\pi)-\Omega(0)]/(8\eta)$ 嘅 Hellmann–Feynman 估計，由兩組局部 anomalous expectations 計算。

|端點|χ256 中央流 ×10³|χ384 能量差 ×10³ t|χ384 K × t|
|---|---:|---:|---:|
|holdW −|1.2074|1.2023|0.02087|
|holdW +|2.1554|1.9857|0.03447|
|holdQ −|2.1356|1.9072|0.03311|
|holdQ +|1.2333|1.2113|0.02103|

表內源強 0.12t。由負端到正端，中央流分別變化 +78.51%、−42.25%，能量讀數變化 +65.16%、−36.48%。百分比嘅分母一律係同組負端。唔應將直接粒子流同能量讀數平均成單一精確效應量。

### 截斷同源強測試

|量度|holdW|holdQ|
|---|---:|---:|
|χ=192，η/t=0.12，能量|+96.9%|−42.0%|
|χ=384，η/t=0.12，能量|+65.2%|−36.5%|
|χ=384，η/t=0.06，能量|+54.6%|−33.4%|
|χ=384，η/t=0.06，源強導數|+73.0%|−38.8%|
|χ=256，η/t=0.12，直接電流|+78.5%|−42.2%|

方向一致，百分比未收斂。較弱源下能量差細至約 0.00032t，容易受有限 χ 影響。χ=384、η/t=0.06 嘅最大末輪能量變化約 0.000018t，唔係誤差上界。U=0 嘅 holdW 正端、η/t=0.12，DMRG 能量差相對精確解偏高 19.35%（χ=192）及 3.30%（χ=384）。呢個 benchmark 唔可以當成 U=8 嘅校正因子。共 40 組 DMRG，包括 8 組粒子數基準、24 組 U=8 實數相位、4 組複數電流、4 組自由系統核對。

## 3　用同一零源基態構造反例

同一個有限、非簡併、守恆粒子數嘅零源基態，等時關聯只加總配對移除矩陣元。但二階能量反應有加同減兩個 sector，而且要按激發代價加權。令 $F_X^-=D_X$、$F_X^+=D_X^\dagger$，$a^s_{Xm}=\langle m,N+2s|F_X^s|0,N\rangle$，則

$$
M_{AB}=\sum_m (a^-_{Am})^*a^-_{Bm},\qquad
K_{AB}=\sum_{s=\pm1}\sum_m
\frac{\operatorname{Re}[(a^s_{Am})^*a^s_{Bm}]}{E_m(N+2s)-E_0(N)-2s\mu}.
$$

喺呢個實數零源模型，K 係上述弱源極限。交叉矩陣元可以正負相消。若 μ 改變但未穿過能級，基態同所有零源等時觀測不變，分母仍然會變。呢個係相對外部配對源嘅能量調諧，唔係將封閉定粒子系統整體平移能量。

**精確對照。** 用 U=0、holdQ 負端，將 μ 放喺第 10 同 11 個空間軌道能級之間。三次基態都佔據同樣十個雙佔軌道，N=20、M=0.00276909，W、Q 完全相同。

|μ 喺能隙嘅位置|減兩粒貢獻|加兩粒貢獻|總 K × t|
|---|---:|---:|---:|
|25%|0.00274|0.03114|0.03388|
|50%|0.00220|0.05006|0.05226|
|75%|0.00202|0.10641|0.10842|

**同一個零源態，K 相差 3.20 倍。** 用獨立 48×48 Nambu 矩陣能量差核對軌道譜求和。呢個係有限能級嘅反例，唔係材料增益預測。未對 U=8 做逐個激發態分解，唔可以將自由系統嘅加粒子主導直接推廣過去。

另外，U=0 喺各自能隙中點、相同幾何同源強 0.12t，直接由能量相位導數得到 holdW +94.29%、holdQ −53.23%。所以效應方向可以由單粒子能譜同外加配對源產生。兩個 U 用各自嘅 μ，直接相減唔係不可約配對頂角。

## 4　對 ZER 嘅含意

如果目標係保留相位反應，可以將上式兩端嘅固定 d 模板換回十個局部 singlet operators，構造 $K_{\alpha\beta}$ 再做 SVD。等價於壓縮帶住 $1/\sqrt{\Delta E}$ 權重嘅加、減配對態。可先喺小系統用 resolvent 驗證，將同一批候選 filters 分別按等時截斷誤差及未見過嘅相位響應誤差排名。今輪只量 d 投影，未計完整 susceptibility matrix。

[Feiguin 等](https://arxiv.org/abs/cond-mat/0612636) 喺摻雜 t-J 梯兩端用相位源同 Josephson 電流。今次係 Hubbard 梯內部兩塊，冇做長度或源位置外推。[Scalapino、White、Zhang](https://journals.aps.org/prb/abstract/10.1103/PhysRevB.47.7995) 討論如何以電流響應區別金屬、絕緣體同超導體。外部誘發嘅有限尺寸電流並唔直接回答嗰個問題。

## 5　重現同核對

- [跨端點對照](contrasts.csv) · [各截面粒子流](current.csv) · [0、π 能量同源強導數](energies.csv) · [自由系統有限源強](quadratic.csv) · [譜分解](spectrum.csv) · [能隙內調諧](detuning.csv)
- [DMRG](../phase_dmrg.py) · [精確 Nambu 同譜求和](../phase_free.py) · [分析](../phase_analysis.py) · [繪圖](../phase_plot.py) · [測試](../test_phase.py)
- [原始計算](runs/) 內 sign=1、−1、0 分別代表 0、π、π/2。n18、n22 用嚟估計化學勢。無源為固定 N，有源檔案嘅 n=20 係初態，N 先係收斂後期望值。所有 raw energies 已包括 −μN。測量矩陣元及電流另記錄喺 JSON，早期實數計算只記錄實部。
- 兩腳梯無源同有源嘅 DMRG 有 canonical norm 警告，最後用 canonical_form() 重做正交化，重新計算 MPO 期望值。重新正交化唔會復原被截斷嘅資訊。直接電流只用 χ=256，能量用 χ=192、384，數值差異應視作系統誤差訊號。八格複數 DMRG 另用完整 bond space 同精確 Nambu 核對能量及電流符號。
- 由 workspace 根目錄執行。第一段可直接由已保存嘅 JSON 重建 CSV 同圖，依賴上一輪 measurements.csv。唔需要大型波函數檔。

```sh
uv run --script research/phase_analysis.py
uv run --script research/phase_plot.py
uv run --no-project --with physics-tenpy==1.1.1 --with numpy==2.5.5 --with scipy==1.18.1 python research/test_phase.py
```

第二段用檔案快取，已有結果直接讀取。完全獨立重算可用 workspace 副本，保留上一輪 response 資料並由空白 phase/runs 目錄開始。

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for area in holdW holdQ; do
    for v in -0.15 0.15; do
        uv run --script research/phase_dmrg.py "$area" "$v" --chi 192 --eta 0.12
        uv run --script research/phase_dmrg.py "$area" "$v" --chi 384 --eta 0.12 0.06
        uv run --script research/phase_dmrg.py "$area" "$v" --chi 256 --current --eta 0.12
    done
done
uv run --script research/phase_free.py
```
