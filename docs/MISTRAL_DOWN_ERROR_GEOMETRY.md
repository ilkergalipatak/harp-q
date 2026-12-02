# Fixed-input error geometry of Mistral's purchased down projection

Registered before measurement, following the [role crossover](MISTRAL_W2_TRELLIS.md).
No fitting, new data, panel E, publication reserve or deployment. Use only the
existing authenticated V4, two-state and original BF16 Mistral-7B-v0.1
weights on WSL2 GPU 0. Replay two frozen full-model carriers: original up
with original down, and original up with two-state down. Their logits must
reproduce the earlier independent runs exactly. For each carrier, use its
own actual intermediate and its own cheap (20;60,12,0) route, **identical
for both evaluated down codecs**. Do not feed the counterfactual into the
next layer. Full panel A, 64 windows × 48 suffix positions, 32 layers.

With Rj=Wj−Wbf16, write the applied output error as u+p, where u=R2 z0
uses the 52 unpurchased groups, and p=R4 z4 + R6 z6 uses the 48 shallow
and 12 deeper groups. Measure ||u||², ||p||², 2〈u,p〉 and independently
the SSE from applied output minus BF16 output. For both partitions also
calculate the diagonal-only prediction sum_i z_i² ||R[:,i]||²; it omits
all off-diagonal covariance but retains true column energy and selection.
Report all-W2/W4/W6 output errors, not as equal-price policies.

Primary metric: average of 32 layer ratios (pooled two-state applied SSE
over pooled V4 SSE within each layer). Pair by whole window for a two-sided
95% bootstrap interval (10,000 draws, seed 620518); report both carriers
separately, not as independent samples. Break changes into five signed
terms in the same denominator: unpaid/paid diagonal, unpaid/paid internal
off-diagonal, between-partition cross. Also report pooled SSE, layer wins
and both halves. No interpretation of this local metric as an NLL cause.
If local error rises on both paths, target the dominant positive component;
if it instead falls while NLL worsens, measure downstream sensitivity before
paying for a more accurate local quantizer. Mixed/inconclusive signs warrant
no promotion. Preserve model-free window measurements for independent audit.
