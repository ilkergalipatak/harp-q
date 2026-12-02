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

### Completed on WSL2 / RTX 4090 GPU 0

Full-weight SSE ratios (two-state / V4, lower is better) were 0.93888 at
W2, 0.91675 at W4 and 0.87897 at W6. For fixed **actual** inputs and
purchases on the all-V4 carrier, the mean layer applied-SSE ratio was
0.91924 (paired 95% CI 0.91653–0.92004); on the two-state-down carrier
it was 0.91921 (0.91650–0.92000). 31/32 layers improved on each; pooled
ratios were 0.86946 / 0.86997. Layer 0 was the sole loser (1.11731);
layer 1 had the largest reduction (0.33017 on V4). Prior carrier logits
were byte-identical. The largest coordinate-check relative L2 was 1.14e−5.

On the V4 carrier the change in normalized SSE separated into −0.04529
unpaid diagonal, −0.03478 paid diagonal, −0.00063 and +0.00038 internal
off-diagonal, and −0.00044 between the two partitions. The cross term
did not explain the higher language loss. See the [causal interventions](MISTRAL_DOWN_SENSITIVITY.md).
