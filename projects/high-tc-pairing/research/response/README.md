# 局部配對權重同跨區域重疊，可唔可以分開調節？

**第三輪研究 · 2×12 開邊界 Hubbard ladder · 22 組新增 DMRG 計算 · 3 個既有零場基準**

## 主要結果

可以近似分開調節兩個**等時觀測量**。我哋用三個局部電位量度反應，設計兩個冇用嚟擬合嘅組合電位，再提高 bond dimension 同改初態重算。兩個方向都按預期變化。今次冇量到 pair binding energy、相位剛度、電流、電阻或臨界溫度。

![單區電位掃描同兩個組合電位嘅驗證](control.png)

左圖沿每條線由負電位走向正電位，中央交點係零場。右圖由負端改到正端。百分比基準係該組負端，唔係零場。兩個電位端點嘅 W 幾乎相同，唔代表整段路徑保持 W 恆定。

### 物理圖像

令 $D_A,D_B$ 係兩塊上嘅局部 singlet pair annihilation operators。用[第一輪](../ladder/README.md)嘅正規化，兩條橫向 leg bonds 各 +1/2，兩條 rung bonds 各 −1/2。呢次固定 d-like 模板，唔重新學習。定義兩個少咗兩粒電子嘅多體向量

$$
|a\rangle=D_A|\Psi\rangle,\qquad |b\rangle=D_B|\Psi\rangle .
$$

局部權重 $W_A=\langle a|a\rangle$、$W_B=\langle b|b\rangle$。跨區域原始關聯有一個精確分解

$$
M=\langle a|b\rangle=WQ,\qquad
W=\sqrt{W_A W_B},\qquad Q=\frac{\langle a|b\rangle}{\|a\|\|b\|}.
$$

W 反映移除特定形狀嘅一對電子有幾大權重，包含總佔據同短距 spin 結構。Q 量度喺兩個位置移除一對之後，剩餘多體態有幾相似。Q 用固定實 hopping gauge，兩端 d 模板符號固定。Q 細可以源自兩個操作留低唔同嘅背景，唔等於量度到傳輸損耗。W 同 Q 係同一等式入面嘅兩個量，將其中一個固定之後，M 同另一個一齊變係代數結果。真正測試係能否事前由單區反應預測出控制兩者嘅電位。

我哋亦用同一狀態上下自旋單粒子密度矩陣扣除正常 Wick 收縮，得到 $C=M-M_{\rm Wick}$。local_C 係兩端各自同樣扣除後嘅算術平均。C 可以包括各種非 Gaussian 關聯，唔係獨立量度 pairing interaction。d_share 係 $|C|^2/\|C_{10\times10}\|_F^2$，檢查上次 ZER 提出嘅壓縮問題。

## 1　固定幾何，移動電位

[上一輪](../long_ladder/README.md)平移兩個區域，同時改變邊界距離同局部密度。今次固定中央窗口，24 個 sites、20 粒電子、總 Sz=0、U/t=8、t′=0、開邊界。每列上下兩個 sites 同電位。

```
列       0  1  2  3  4  5  6  7  8  9 10 11
位置     ·  ·  O  A  A  G  G  B  B  O  ·  ·
G        0  0  0  0  0  1  1  0  0  0  0  0
P        0  0  0  ½  ½  0  0  ½  ½  0  0  0
O        0  0  1  0  0  0  0  0  0  1  0  0
```

$H(v)=H_0+v\sum_i f_i n_i$。TeNPy 輸入 $\mu_i=-vf_i$。正 v 提高電子位能，總電荷固定，洞會重新分佈。G、P、O 各自嘅權重總和都係 4，唔係同一每 site 電位。O 同樣會改變全系統，唔係預期零效應嘅空白組。

χ=512，v 由 −0.2t 到 +0.2t

|位置|局部 W|局部扣 Wick|原始 M|正規化 Q|跨區 C|
|---|---:|---:|---:|---:|---:|
|中間 G|+3.81%|+0.85%|+65.40%|+59.34%|+45.70%|
|兩塊 P|−22.46%|−32.52%|+25.82%|+62.26%|+17.58%|
|外圍 O|+16.42%|+22.63%|+13.32%|−2.66%|+54.83%|

**外圍係重要反例。** O 嘅 Q 略跌，但 C 升幅甚至高過 G。原始 M 同扣除項都會變，唔可以話中間區域獨佔跨區域關聯嘅控制。G 測試喺 χ=768 時，中間洞濃度由 11.76% 升到 19.90%，兩塊平均由 20.78% 跌到 20.09%。電位係控制變量，洞密度係反應之一；未識別洞密度本身嘅獨立因果效應。

## 2　用反應矩陣設計新電位

用 χ=512 同 ±0.2t 中心差分，每欄係對一個電位振幅 v/t 嘅估算斜率。兩個量嘅數值尺度不同，無需以矩陣元素大小直接比較物理重要性。

$$
\frac{\partial(W,Q)}{\partial(G,P)}
\simeq
\begin{pmatrix}
0.018578 & -0.124457 \\
0.010610 & 0.011020
\end{pmatrix}.
$$

用 ±0.1t 重算，第一行約 (0.01800, −0.12470)，第二行約 (0.01045, 0.01100)。用第一個矩陣分別消去一階 W 或 Q 變化，固定係數，唔用新結果調參。

- **holdW** 用 $G+0.14927P$。電位由 −0.15t 翻轉到 +0.15t，P 範圍每 site 實際振幅約 0.0112t。
- **holdQ** 用 $P-1.0386G$。同樣翻轉，P 同 G 每 site 振幅分別係 0.075t 同 0.15579t，符號相反。

|新電位|χ|W 端點變化|Q 端點變化|C 端點變化|
|---|---:|---:|---:|---:|
|holdW|512|−0.095%|+49.80%|+34.69%|
|holdW|768|+0.023%|+45.70%|+31.48%|
|holdQ|512|−19.80%|+1.11%|−14.35%|
|holdQ|768|−19.88%|+2.00%|−13.71%|

高 χ 嘅 holdW 由 W=0.197996 到 0.198042，Q=0.007834 到 0.011415。零場 W=0.196285。預測 ΔQ=0.003676，實測 0.003580。原始 ΔM=0.000709，當中 ΔC=0.000375，約佔 53%，餘下係 Wick 部分。局部扣 Wick 權重下降 3.68%，所以唔可以話所有局部物理都固定。高 χ 嘅 holdQ 由 W=0.220368 到 0.176550，預測 ΔW=−0.043126，實測 −0.043818；Q 由 0.009206 到 0.009390，偏離目標零變化。

**同 ZER 嘅直接關係。** holdW 令固定 d 方向嘅 C 上升約 31%，但 d_share 由 11.56% 跌到 9.60%。要將「訊號增大」同「單一 filter 概括到成個矩陣」分開。下一版 distiller 應同時報告絕對強度同截斷誤差。

## 3　對照同限制

- 同一幾何同 N，U=0 直接填滿最低十個空間軌道。holdW 令 **Q 升 82.26%**，C 按 Wick 定理恆為零。Q 升幅本身唔係多體配對證據。U=8 嘅 C 有反應，亦未分辨磁、自旋單態、密度同超導效應。
- χ=768 驗證同時將初態洞位置移一列；χ 同初態嘅效應未逐一分離。兩個 χ 方向相同但細微殘差會變號，唔應將 0.023% 當成可保證嘅控制精度。χ=512、768 最大末輪 discarded weight 分別 3.38×10⁻⁵、9.70×10⁻⁶。部分 run 有 canonical norm 警告，重做 canonicalization 並逐點檢查右正交同局部密度。未做無限 χ 外推。
- 2×6 χ=768 同獨立 exact diagonalization 嘅兩端 W、M、C 每項差少於 4×10⁻⁸。核對原有零場矩陣、粒子數、自旋、Cauchy–Schwarz 上界、能量割線同兩端密度導數嘅凹性界限。25 個狀態包含不同精度，唔係 25 個獨立統計樣本。
- 以上只支持短梯指定 singlet operator 嘅靜態反應。單純沿開梯所有縱向 hopping 加均勻相位，可用局部 gauge 變換移除，唔係有效剛度測試。

## 4　文獻對照同下一個決定性實驗

[Shen、Zhang、Qin](https://arxiv.org/abs/2303.16487) 指出兩腳梯嘅參考鍵位置同截斷影響好大，尤其提醒 1/6 附近嘅長距離解讀。呢次固定窗口避免平移混淆，但仍然會受開邊界影響。[Karakonstantakis 等](https://arxiv.org/abs/1008.3908) 分別計算配對尺度同相位剛度，示範點解等時權重唔夠。

[Maier 等](https://arxiv.org/abs/0912.2092) 比較二維外加電荷調制嘅尺度，[Jiang 與 Kivelson](https://arxiv.org/abs/2105.07048) 調整四腳同六腳圓柱嘅橫向 hopping，兩者都發現某啲調制可以增強配對。[Wessel 等](https://arxiv.org/abs/cond-mat/0206344) 研究兩腳之間嘅化學勢差，發現可以壓低配對。擾動方向、模型同量度要逐一分清。

[Shang 與 Yang 嘅 2026 preprint](https://arxiv.org/abs/2611.16430) 報告局部配對明顯但遠距跨 stripe 訊號未能解析。[Ye 等嘅 cuprate STM 研究](https://arxiv.org/abs/2306.05926) 觀察到局部電子譜同全局相位建立之間嘅區別。兩者都唔係呢個 ladder 結果嘅直接驗證。

**下一個判準係引入相位。** 參照 [Feiguin 等嘅 t-J 梯](https://arxiv.org/abs/cond-mat/0612636)，在 A、B 接入可控相位嘅弱配對源，保留粒子數 parity、調整化學勢以對齊平均密度。計算 $[E(\pi)-E(0)]/(4\eta^2)$ 嘅弱源極限，其中 η 為兩源等幅強度。測試 holdW 能否同步改變跨區配對響應，並用多個源強、距離、梯長同 U=0 對照。若 Q 上升但相位響應不升，「靜態重疊係傳輸代理」嘅假設就失去支持。即使相位響應上升，仍需區別有限系統嘅接近效應、電荷剛度同真正超流權重，見 [Scalapino、White、Zhang](https://journals.aps.org/prb/abstract/10.1103/PhysRevB.47.7995)。硬件耗散需要另外計頻率、溫度同電流響應。

## 5　重現同數據

[全部量度](measurements.csv) · [差分斜率](slopes.csv) · [端點比較同線性預測](contrasts.csv) · [圖](control.png)

每個壓縮檔儲存矩陣、密度同觀測量。檔名為區域、帶符號振幅、χ、初態平移。contrast 用正端除負端減一。由 repo root 執行，已保存嘅 CSV 可以直接重畫圖。

```sh
uv run --script research/response_compare.py
uv run --no-project --with physics-tenpy==1.1.1 --with numpy==2.5.5 --with scipy==1.18.1 python research/test_response.py
```

要完全重算，先用上一輪 ladder_dmrg.py 生成 tmp/ladder_mps 嘅零場 cache，然後執行

```sh
for area in gap blocks outside; do
    for v in 0.1 0.2; do
        uv run --script research/response_run.py "$area" 512 "$v"
    done
done
uv run --script research/response_run.py gap 768 0.2 --shift 1
for area in holdW holdQ; do
    uv run --script research/response_run.py "$area" 512 0.15
    uv run --script research/response_run.py "$area" 768 0.15 --shift 1
done
uv run --script research/response_measure.py
uv run --script research/response_compare.py
```
