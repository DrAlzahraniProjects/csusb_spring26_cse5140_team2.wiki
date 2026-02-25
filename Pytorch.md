<html>
<body>
<!--StartFragment--><h1 data-start="350" data-end="371">📌 What is PyTorch?</h1>
<p data-start="373" data-end="427"><strong data-start="373" data-end="384">PyTorch</strong> is an open-source Python library used for:</p>
<ul data-start="429" data-end="560">
<li data-start="429" data-end="449">
<p data-start="431" data-end="449">🧠 Deep Learning</p>
</li>
<li data-start="450" data-end="472">
<p data-start="452" data-end="472">👁 Computer Vision</p>
</li>
<li data-start="473" data-end="507">
<p data-start="475" data-end="507">🗣 Natural Language Processing</p>
</li>
<li data-start="508" data-end="531">
<p data-start="510" data-end="531">🔊 Audio Processing</p>
</li>
<li data-start="532" data-end="560">
<p data-start="534" data-end="560">🤖 Research &amp; AI Systems</p>
</li>
</ul>
<p data-start="562" data-end="579">It allows you to:</p>
<ul data-start="581" data-end="692">
<li data-start="581" data-end="604">
<p data-start="583" data-end="604">Build neural networks</p>
</li>
<li data-start="605" data-end="638">
<p data-start="607" data-end="638">Automatically compute gradients</p>
</li>
<li data-start="639" data-end="665">
<p data-start="641" data-end="665">Train models efficiently</p>
</li>
<li data-start="666" data-end="692">
<p data-start="668" data-end="692">Run computations on GPUs</p>
</li>
</ul>
<hr data-start="694" data-end="697">
<h1 data-start="699" data-end="729">🏗 How PyTorch Is Structured</h1>
<p data-start="731" data-end="781">PyTorch is organized into several core components:</p>
<pre class="overflow-visible! px-0!" data-start="783" data-end="917"><div class="relative w-full my-4"><div class=""><div class="relative"><div class="h-full min-h-0 min-w-0"><div class="h-full min-h-0 min-w-0"><div class="border corner-superellipse/1.1 border-token-border-light bg-token-bg-elevated-secondary rounded-3xl"><div class="pointer-events-none absolute inset-x-4 top-12 bottom-4"><div class="pointer-events-none sticky z-40 shrink-0 z-1!"><div class="sticky bg-token-border-light"></div></div></div><div class="pointer-events-none absolute inset-x-px top-6 bottom-6"><div class="sticky z-1!"><div class="bg-token-bg-elevated-secondary sticky"></div></div></div><div class="corner-superellipse/1.1 rounded-3xl bg-token-bg-elevated-secondary"><div class="relative z-0 flex max-w-full"><div id="code-block-viewer" dir="ltr" class="q9tKkq_viewer cm-editor z-10 light:cm-light dark:cm-light flex h-full w-full flex-col items-stretch ͼ5 ͼj"><div class="cm-scroller"><div class="cm-content q9tKkq_readonly"><span>torch</span><br><span>├── tensors</span><br><span>├── autograd</span><br><span>├── nn (neural networks)</span><br><span>├── optim (optimizers)</span><br><span>├── utils (data loading)</span><br><span>└── cuda (GPU support)</span></div></div></div></div></div></div></div></div><div class=""><div class=""></div></div></div></div></div></pre>
<hr data-start="919" data-end="922">
<h1 data-start="924" data-end="968">1️⃣ Tensors (The Foundation of Everything)</h1>
<p data-start="970" data-end="1032">A <strong data-start="972" data-end="982">tensor</strong> is a multi-dimensional array (like NumPy arrays).</p>
<h3 data-start="1034" data-end="1046">Examples</h3>
<pre class="overflow-visible! px-0!" data-start="1048" data-end="1240"><div class="relative w-full my-4"><div class=""><div class="relative"><div class="h-full min-h-0 min-w-0"><div class="h-full min-h-0 min-w-0"><div class="border corner-superellipse/1.1 border-token-border-light bg-token-bg-elevated-secondary rounded-3xl"><div class="pointer-events-none absolute inset-x-4 top-12 bottom-4"><div class="pointer-events-none sticky z-40 shrink-0 z-1!"><div class="sticky bg-token-border-light"></div></div></div><div class="pointer-events-none absolute inset-x-px top-6 bottom-6"><div class="sticky z-1!"><div class="bg-token-bg-elevated-secondary sticky"></div></div></div><div class="corner-superellipse/1.1 rounded-3xl bg-token-bg-elevated-secondary"><div class="relative z-0 flex max-w-full"><div id="code-block-viewer" dir="ltr" class="q9tKkq_viewer cm-editor z-10 light:cm-light dark:cm-light flex h-full w-full flex-col items-stretch ͼ5 ͼj"><div class="cm-scroller"><div class="cm-content q9tKkq_readonly"><span class="ͼ8">import</span><span> </span><span class="ͼe">torch</span><br><br><span class="ͼ6"># Scalar (0D)</span><br><span class="ͼe">a</span><span> </span><span class="ͼ8">=</span><span> </span><span class="ͼe">torch</span><span class="ͼ8">.</span><span>tensor(</span><span class="ͼb">5</span><span>)</span><br><br><span class="ͼ6"># Vector (1D)</span><br><span class="ͼe">b</span><span> </span><span class="ͼ8">=</span><span> </span><span class="ͼe">torch</span><span class="ͼ8">.</span><span>tensor([</span><span class="ͼb">1</span><span>, </span><span class="ͼb">2</span><span>, </span><span class="ͼb">3</span><span>])</span><br><br><span class="ͼ6"># Matrix (2D)</span><br><span class="ͼe">c</span><span> </span><span class="ͼ8">=</span><span> </span><span class="ͼe">torch</span><span class="ͼ8">.</span><span>tensor([[</span><span class="ͼb">1</span><span>, </span><span class="ͼb">2</span><span>], [</span><span class="ͼb">3</span><span>, </span><span class="ͼb">4</span><span>]])</span><br><br><span class="ͼ6"># 3D tensor</span><br><span class="ͼe">d</span><span> </span><span class="ͼ8">=</span><span> </span><span class="ͼe">torch</span><span class="ͼ8">.</span><span>randn(</span><span class="ͼb">2</span><span>, </span><span class="ͼb">3</span><span>, </span><span class="ͼb">4</span><span>)</span></div></div></div></div></div></div></div></div><div class=""><div class=""></div></div></div></div></div></pre>
<hr data-start="1242" data-end="1245">
<h2 data-start="1247" data-end="1267">Tensor Operations</h2>
<pre class="overflow-visible! px-0!" data-start="1269" data-end="1398"><div class="relative w-full my-4"><div class=""><div class="relative"><div class="h-full min-h-0 min-w-0"><div class="h-full min-h-0 min-w-0"><div class="border corner-superellipse/1.1 border-token-border-light bg-token-bg-elevated-secondary rounded-3xl"><div class="pointer-events-none absolute inset-x-4 top-12 bottom-4"><div class="pointer-events-none sticky z-40 shrink-0 z-1!"><div class="sticky bg-token-border-light"></div></div></div><div class="pointer-events-none absolute inset-x-px top-6 bottom-6"><div class="sticky z-1!"><div class="bg-token-bg-elevated-secondary sticky"></div></div></div><div class="corner-superellipse/1.1 rounded-3xl bg-token-bg-elevated-secondary"><div class="relative z-0 flex max-w-full"><div id="code-block-viewer" dir="ltr" class="q9tKkq_viewer cm-editor z-10 light:cm-light dark:cm-light flex h-full w-full flex-col items-stretch ͼ5 ͼj"><div class="cm-scroller"><div class="cm-content q9tKkq_readonly"><span class="ͼe">x</span><span> </span><span class="ͼ8">=</span><span> </span><span class="ͼe">torch</span><span class="ͼ8">.</span><span>tensor([</span><span class="ͼb">1.0</span><span>, </span><span class="ͼb">2.0</span><span>, </span><span class="ͼb">3.0</span><span>])</span><br><span class="ͼe">y</span><span> </span><span class="ͼ8">=</span><span> </span><span class="ͼe">torch</span><span class="ͼ8">.</span><span>tensor([</span><span class="ͼb">4.0</span><span>, </span><span class="ͼb">5.0</span><span>, </span><span class="ͼb">6.0</span><span>])</span><br><br><span class="ͼe">print</span><span>(</span><span class="ͼe">x</span><span> </span><span class="ͼ8">+</span><span> </span><span class="ͼe">y</span><span>)</span><br><span class="ͼe">print</span><span>(</span><span class="ͼe">x</span><span> </span><span class="ͼ8">*</span><span> </span><span class="ͼe">y</span><span>)</span><br><span class="ͼe">print</span><span>(</span><span class="ͼe">torch</span><span class="ͼ8">.</span><span>mean(</span><span class="ͼe">x</span><span>))</span></div></div></div></div></div></div></div></div><div class=""><div class=""></div></div></div></div></div></pre>
<hr data-start="1400" data-end="1403">
<h2 data-start="1405" data-end="1421">Tensor Shapes</h2>
<p data-start="1423" data-end="1462">Understanding shapes is VERY important.</p>
<pre class="overflow-visible! px-0!" data-start="1464" data-end="1537"><div class="relative w-full my-4"><div class=""><div class="relative"><div class="h-full min-h-0 min-w-0"><div class="h-full min-h-0 min-w-0"><div class="border corner-superellipse/1.1 border-token-border-light bg-token-bg-elevated-secondary rounded-3xl"><div class="pointer-events-none absolute inset-x-4 top-12 bottom-4"><div class="pointer-events-none sticky z-40 shrink-0 z-1!"><div class="sticky bg-token-border-light"></div></div></div><div class="pointer-events-none absolute inset-x-px top-6 bottom-6"><div class="sticky z-1!"><div class="bg-token-bg-elevated-secondary sticky"></div></div></div><div class="corner-superellipse/1.1 rounded-3xl bg-token-bg-elevated-secondary"><div class="relative z-0 flex max-w-full"><div id="code-block-viewer" dir="ltr" class="q9tKkq_viewer cm-editor z-10 light:cm-light dark:cm-light flex h-full w-full flex-col items-stretch ͼ5 ͼj"><div class="cm-scroller"><div class="cm-content q9tKkq_readonly"><span class="ͼe">x</span><span> </span><span class="ͼ8">=</span><span> </span><span class="ͼe">torch</span><span class="ͼ8">.</span><span>randn(</span><span class="ͼb">5</span><span>, </span><span class="ͼb">3</span><span>)</span><br><span class="ͼe">print</span><span>(</span><span class="ͼe">x</span><span class="ͼ8">.</span><span>shape)   </span><span class="ͼ6"># torch.Size([5, 3])</span></div></div></div></div></div></div></div></div><div class=""><div class=""></div></div></div></div></div></pre>
<p data-start="1539" data-end="1562">Shape example meanings:</p>
<ul data-start="1564" data-end="1641">
<li data-start="1564" data-end="1590">
<p data-start="1566" data-end="1590"><code data-start="1566" data-end="1590">[batch_size, features]</code></p>
</li>
<li data-start="1591" data-end="1641">
<p data-start="1593" data-end="1641"><code data-start="1593" data-end="1632">[batch_size, channels, height, width]</code> (images)</p>
</li>
</ul>
<hr data-start="1643" data-end="1646">
<h1 data-start="1648" data-end="1690">2️⃣ Autograd (Automatic Differentiation)</h1>
<p data-start="1692" data-end="1753">PyTorch automatically tracks operations to compute gradients.</p>
<h3 data-start="1755" data-end="1779">Why Gradients Matter</h3>
<p data-start="1781" data-end="1799">Gradients tell us:</p>
<blockquote data-start="1801" data-end="1853">
<p data-start="1803" data-end="1853">“How should I change this weight to reduce error?”</p>
</blockquote>
<hr data-start="1855" data-end="1858">
<h2 data-start="1860" data-end="1870">Example</h2>
<pre class="overflow-visible! px-0!" data-start="1872" data-end="1970"><div class="relative w-full my-4"><div class=""><div class="relative"><div class="h-full min-h-0 min-w-0"><div class="h-full min-h-0 min-w-0"><div class="border corner-superellipse/1.1 border-token-border-light bg-token-bg-elevated-secondary rounded-3xl"><div class="pointer-events-none absolute inset-x-4 top-12 bottom-4"><div class="pointer-events-none sticky z-40 shrink-0 z-1!"><div class="sticky bg-token-border-light"></div></div></div><div class="pointer-events-none absolute inset-x-px top-6 bottom-6"><div class="sticky z-1!"><div class="bg-token-bg-elevated-secondary sticky"></div></div></div><div class="corner-superellipse/1.1 rounded-3xl bg-token-bg-elevated-secondary"><div class="relative z-0 flex max-w-full"><div id="code-block-viewer" dir="ltr" class="q9tKkq_viewer cm-editor z-10 light:cm-light dark:cm-light flex h-full w-full flex-col items-stretch ͼ5 ͼj"><div class="cm-scroller"><div class="cm-content q9tKkq_readonly"><span class="ͼe">x</span><span> </span><span class="ͼ8">=</span><span> </span><span class="ͼe">torch</span><span class="ͼ8">.</span><span>tensor(</span><span class="ͼb">3.0</span><span>, </span><span class="ͼe">requires_grad</span><span class="ͼ8">=</span><span class="ͼb">True</span><span>)</span><br><span class="ͼe">y</span><span> </span><span class="ͼ8">=</span><span> </span><span class="ͼe">x</span><span class="ͼ8">**</span><span class="ͼb">2</span><span> </span><span class="ͼ8">+</span><span> </span><span class="ͼb">2</span><span class="ͼ8">*</span><span class="ͼe">x</span><br><span class="ͼe">y</span><span class="ͼ8">.</span><span>backward()</span><br><br><span class="ͼe">print</span><span>(</span><span class="ͼe">x</span><span class="ͼ8">.</span><span>grad)</span></div></div></div></div></div></div></div></div><div class=""><div class=""></div></div></div></div></div></pre>
<p data-start="1972" data-end="2025">PyTorch builds a <strong data-start="1989" data-end="2010">computation graph</strong> automatically.</p>
<hr data-start="2027" data-end="2030">
<h1 data-start="2032" data-end="2066">3️⃣ Neural Networks (<code data-start="2055" data-end="2065">torch.nn</code>)</h1>
<p data-start="2068" data-end="2103">Neural networks are made of layers.</p>
<p data-start="2105" data-end="2119">Common layers:</p>
<div class="TyagGW_tableContainer"><div tabindex="-1" class="group TyagGW_tableWrapper flex flex-col-reverse w-fit">
Layer | Purpose
-- | --
nn.Linear | Fully connected layer
nn.ReLU | Activation function
nn.Sigmoid | Activation
nn.Conv2d | Convolution (images)
nn.LSTM | Sequence models

</div></div>
<p data-start="3260" data-end="3268">Example:</p>
<pre class="overflow-visible! px-0!" data-start="3270" data-end="3342"><div class="relative w-full my-4"><div class=""><div class="relative"><div class="h-full min-h-0 min-w-0"><div class="h-full min-h-0 min-w-0"><div class="border corner-superellipse/1.1 border-token-border-light bg-token-bg-elevated-secondary rounded-3xl"><div class="pointer-events-none absolute inset-x-4 top-12 bottom-4"><div class="pointer-events-none sticky z-40 shrink-0 z-1!"><div class="sticky bg-token-border-light"></div></div></div><div class="pointer-events-none absolute inset-x-px top-6 bottom-6"><div class="sticky z-1!"><div class="bg-token-bg-elevated-secondary sticky"></div></div></div><div class="corner-superellipse/1.1 rounded-3xl bg-token-bg-elevated-secondary"><div class="relative z-0 flex max-w-full"><div id="code-block-viewer" dir="ltr" class="q9tKkq_viewer cm-editor z-10 light:cm-light dark:cm-light flex h-full w-full flex-col items-stretch ͼ5 ͼj"><div class="cm-scroller"><div class="cm-content q9tKkq_readonly"><span class="ͼe">optimizer</span><span> </span><span class="ͼ8">=</span><span> </span><span class="ͼe">torch</span><span class="ͼ8">.</span><span>optim</span><span class="ͼ8">.</span><span>Adam(</span><span class="ͼe">model</span><span class="ͼ8">.</span><span>parameters(), </span><span class="ͼe">lr</span><span class="ͼ8">=</span><span class="ͼb">0.001</span><span>)</span></div></div></div></div></div></div></div></div><div class=""><div class=""></div></div></div></div></div></pre>
<hr data-start="3344" data-end="3347">
<h1 data-start="3349" data-end="3376">🔁 The Full Training Loop</h1>
<p data-start="3378" data-end="3407">This is the heart of PyTorch.</p>
<pre class="overflow-visible! px-0!" data-start="3409" data-end="3689"><div class="relative w-full my-4"><div class=""><div class="relative"><div class="h-full min-h-0 min-w-0"><div class="h-full min-h-0 min-w-0"><div class="border corner-superellipse/1.1 border-token-border-light bg-token-bg-elevated-secondary rounded-3xl"><div class="pointer-events-none absolute inset-x-4 top-12 bottom-4"><div class="pointer-events-none sticky z-40 shrink-0 z-1!"><div class="sticky bg-token-border-light"></div></div></div><div class="pointer-events-none absolute inset-x-px top-6 bottom-6"><div class="sticky z-1!"><div class="bg-token-bg-elevated-secondary sticky"></div></div></div><div class="corner-superellipse/1.1 rounded-3xl bg-token-bg-elevated-secondary"><div class="relative z-0 flex max-w-full"><div id="code-block-viewer" dir="ltr" class="q9tKkq_viewer cm-editor z-10 light:cm-light dark:cm-light flex h-full w-full flex-col items-stretch ͼ5 ͼj"><div class="cm-scroller"><div class="cm-content q9tKkq_readonly"><span class="ͼ8">for</span><span> </span><span class="ͼe">epoch</span><span> </span><span class="ͼ8">in</span><span> </span><span class="ͼe">range</span><span>(</span><span class="ͼe">epochs</span><span>):</span><br><br><span>    </span><span class="ͼ6"># Forward pass</span><br><span>    </span><span class="ͼe">predictions</span><span> </span><span class="ͼ8">=</span><span> </span><span class="ͼe">model</span><span>(</span><span class="ͼe">x</span><span>)</span><br><br><span>    </span><span class="ͼ6"># Compute loss</span><br><span>    </span><span class="ͼe">loss</span><span> </span><span class="ͼ8">=</span><span> </span><span class="ͼe">loss_fn</span><span>(</span><span class="ͼe">predictions</span><span>, </span><span class="ͼe">y</span><span>)</span><br><br><span>    </span><span class="ͼ6"># Clear old gradients</span><br><span>    </span><span class="ͼe">optimizer</span><span class="ͼ8">.</span><span>zero_grad()</span><br><br><span>    </span><span class="ͼ6"># Backward pass</span><br><span>    </span><span class="ͼe">loss</span><span class="ͼ8">.</span><span>backward()</span><br><br><span>    </span><span class="ͼ6"># Update weights</span><br><span>    </span><span class="ͼe">optimizer</span><span class="ͼ8">.</span><span>step()</span></div></div></div></div></div></div></div></div><div class=""><div class=""></div></div></div></div></div></pre>
<hr data-start="3691" data-end="3694">
<h1 data-start="3696" data-end="3725">📊 Data Handling in PyTorch</h1>
<p data-start="3727" data-end="3760">Large datasets are handled using:</p>
<ul data-start="3762" data-end="3788">
<li data-start="3762" data-end="3773">
<p data-start="3764" data-end="3773"><code data-start="3764" data-end="3773">Dataset</code></p>
</li>
<li data-start="3774" data-end="3788">
<p data-start="3776" data-end="3788"><code data-start="3776" data-end="3788">DataLoader</code></p>
</li>
</ul>
<p data-start="3790" data-end="3798">Example:</p>
<pre class="overflow-visible! px-0!" data-start="3800" data-end="4023"><div class="relative w-full my-4"><div class=""><div class="relative"><div class="h-full min-h-0 min-w-0"><div class="h-full min-h-0 min-w-0"><div class="border corner-superellipse/1.1 border-token-border-light bg-token-bg-elevated-secondary rounded-3xl"><div class="pointer-events-none absolute inset-x-4 top-12 bottom-4"><div class="pointer-events-none sticky z-40 shrink-0 z-1!"><div class="sticky bg-token-border-light"></div></div></div><div class="pointer-events-none absolute inset-x-px top-6 bottom-6"><div class="sticky z-1!"><div class="bg-token-bg-elevated-secondary sticky"></div></div></div><div class="corner-superellipse/1.1 rounded-3xl bg-token-bg-elevated-secondary"><div class="relative z-0 flex max-w-full"><div id="code-block-viewer" dir="ltr" class="q9tKkq_viewer cm-editor z-10 light:cm-light dark:cm-light flex h-full w-full flex-col items-stretch ͼ5 ͼj"><div class="cm-scroller"><div class="cm-content q9tKkq_readonly"><span class="ͼ8">from</span><span> </span><span class="ͼe">torch</span><span class="ͼ8">.</span><span class="ͼe">utils</span><span class="ͼ8">.</span><span class="ͼe">data</span><span> </span><span class="ͼ8">import</span><span> </span><span class="ͼe">DataLoader</span><span>, </span><span class="ͼe">TensorDataset</span><br><br><span class="ͼe">dataset</span><span> </span><span class="ͼ8">=</span><span> </span><span class="ͼe">TensorDataset</span><span>(</span><span class="ͼe">x</span><span>, </span><span class="ͼe">y</span><span>)</span><br><span class="ͼe">loader</span><span> </span><span class="ͼ8">=</span><span> </span><span class="ͼe">DataLoader</span><span>(</span><span class="ͼe">dataset</span><span>, </span><span class="ͼe">batch_size</span><span class="ͼ8">=</span><span class="ͼb">32</span><span>, </span><span class="ͼe">shuffle</span><span class="ͼ8">=</span><span class="ͼb">True</span><span>)</span><br><br><span class="ͼ8">for</span><span> </span><span class="ͼe">batch_x</span><span>, </span><span class="ͼe">batch_y</span><span> </span><span class="ͼ8">in</span><span> </span><span class="ͼe">loader</span><span>:</span><br><span>    </span><span class="ͼe">predictions</span><span> </span><span class="ͼ8">=</span><span> </span><span class="ͼe">model</span><span>(</span><span class="ͼe">batch_x</span><span>)</span></div></div></div></div></div></div></div></div><div class=""><div class=""></div></div></div></div></div></pre>
<p data-start="4025" data-end="4069">Batching improves performance and stability.</p>
<hr data-start="4071" data-end="4074">
<h1 data-start="4076" data-end="4113">🖼 PyTorch for Images (CNN Example)</h1>
<pre class="overflow-visible! px-0!" data-start="4115" data-end="4270"><div class="relative w-full my-4"><div class=""><div class="relative"><div class="h-full min-h-0 min-w-0"><div class="h-full min-h-0 min-w-0"><div class="border corner-superellipse/1.1 border-token-border-light bg-token-bg-elevated-secondary rounded-3xl"><div class="pointer-events-none absolute inset-x-4 top-12 bottom-4"><div class="pointer-events-none sticky z-40 shrink-0 z-1!"><div class="sticky bg-token-border-light"></div></div></div><div class="pointer-events-none absolute inset-x-px top-6 bottom-6"><div class="sticky z-1!"><div class="bg-token-bg-elevated-secondary sticky"></div></div></div><div class="corner-superellipse/1.1 rounded-3xl bg-token-bg-elevated-secondary"><div class="relative z-0 flex max-w-full"><div id="code-block-viewer" dir="ltr" class="q9tKkq_viewer cm-editor z-10 light:cm-light dark:cm-light flex h-full w-full flex-col items-stretch ͼ5 ͼj"><div class="cm-scroller"><div class="cm-content q9tKkq_readonly"><span class="ͼe">cnn</span><span> </span><span class="ͼ8">=</span><span> </span><span class="ͼe">nn</span><span class="ͼ8">.</span><span>Sequential(</span><br><span>    </span><span class="ͼe">nn</span><span class="ͼ8">.</span><span>Conv2d(</span><span class="ͼb">3</span><span>, </span><span class="ͼb">16</span><span>, </span><span class="ͼe">kernel_size</span><span class="ͼ8">=</span><span class="ͼb">3</span><span>),</span><br><span>    </span><span class="ͼe">nn</span><span class="ͼ8">.</span><span>ReLU(),</span><br><span>    </span><span class="ͼe">nn</span><span class="ͼ8">.</span><span>MaxPool2d(</span><span class="ͼb">2</span><span>),</span><br><span>    </span><span class="ͼe">nn</span><span class="ͼ8">.</span><span>Flatten(),</span><br><span>    </span><span class="ͼe">nn</span><span class="ͼ8">.</span><span>Linear(</span><span class="ͼb">16</span><span class="ͼ8">*</span><span class="ͼb">15</span><span class="ͼ8">*</span><span class="ͼb">15</span><span>, </span><span class="ͼb">10</span><span>)</span><br><span>)</span></div></div></div></div></div></div></div></div><div class=""><div class=""></div></div></div></div></div></pre>
<p data-start="4272" data-end="4280">Used in:</p>
<ul data-start="4281" data-end="4340">
<li data-start="4281" data-end="4303">
<p data-start="4283" data-end="4303">Image classification</p>
</li>
<li data-start="4304" data-end="4322">
<p data-start="4306" data-end="4322">Object detection</p>
</li>
<li data-start="4323" data-end="4340">
<p data-start="4325" data-end="4340">Medical imaging</p>
</li>
</ul>
<hr data-start="4342" data-end="4345">
<h1 data-start="4347" data-end="4374">🔤 PyTorch for Text (NLP)</h1>
<p data-start="4376" data-end="4389">Common tools:</p>
<ul data-start="4391" data-end="4452">
<li data-start="4391" data-end="4407">
<p data-start="4393" data-end="4407"><code data-start="4393" data-end="4407">nn.Embedding</code></p>
</li>
<li data-start="4408" data-end="4419">
<p data-start="4410" data-end="4419"><code data-start="4410" data-end="4419">nn.LSTM</code></p>
</li>
<li data-start="4420" data-end="4452">
<p data-start="4422" data-end="4452">Transformers (via HuggingFace)</p>
</li>
</ul>
<p data-start="4454" data-end="4462">Example:</p>
<pre class="overflow-visible! px-0!" data-start="4464" data-end="4543"><div class="relative w-full my-4"><div class=""><div class="relative"><div class="h-full min-h-0 min-w-0"><div class="h-full min-h-0 min-w-0"><div class="border corner-superellipse/1.1 border-token-border-light bg-token-bg-elevated-secondary rounded-3xl"><div class="pointer-events-none absolute inset-x-4 top-12 bottom-4"><div class="pointer-events-none sticky z-40 shrink-0 z-1!"><div class="sticky bg-token-border-light"></div></div></div><div class="pointer-events-none absolute inset-x-px top-6 bottom-6"><div class="sticky z-1!"><div class="bg-token-bg-elevated-secondary sticky"></div></div></div><div class="corner-superellipse/1.1 rounded-3xl bg-token-bg-elevated-secondary"><div class="relative z-0 flex max-w-full"><div id="code-block-viewer" dir="ltr" class="q9tKkq_viewer cm-editor z-10 light:cm-light dark:cm-light flex h-full w-full flex-col items-stretch ͼ5 ͼj"><div class="cm-scroller"><div class="cm-content q9tKkq_readonly"><span class="ͼe">embedding</span><span> </span><span class="ͼ8">=</span><span> </span><span class="ͼe">nn</span><span class="ͼ8">.</span><span>Embedding(</span><span class="ͼe">num_embeddings</span><span class="ͼ8">=</span><span class="ͼb">10000</span><span>, </span><span class="ͼe">embedding_dim</span><span class="ͼ8">=</span><span class="ͼb">128</span><span>)</span></div></div></div></div></div></div></div></div><div class=""><div class=""></div></div></div></div></div></pre>
<hr data-start="4545" data-end="4548">
<h1 data-start="4550" data-end="4570">⚡ GPU Acceleration</h1>
<p data-start="4572" data-end="4599">Move model and data to GPU:</p>
<pre class="overflow-visible! px-0!" data-start="4601" data-end="4712"><div class="relative w-full my-4"><div class=""><div class="relative"><div class="h-full min-h-0 min-w-0"><div class="h-full min-h-0 min-w-0"><div class="border corner-superellipse/1.1 border-token-border-light bg-token-bg-elevated-secondary rounded-3xl"><div class="pointer-events-none absolute inset-x-4 top-12 bottom-4"><div class="pointer-events-none sticky z-40 shrink-0 z-1!"><div class="sticky bg-token-border-light"></div></div></div><div class="pointer-events-none absolute inset-x-px top-6 bottom-6"><div class="sticky z-1!"><div class="bg-token-bg-elevated-secondary sticky"></div></div></div><div class="corner-superellipse/1.1 rounded-3xl bg-token-bg-elevated-secondary"><div class="relative z-0 flex max-w-full"><div id="code-block-viewer" dir="ltr" class="q9tKkq_viewer cm-editor z-10 light:cm-light dark:cm-light flex h-full w-full flex-col items-stretch ͼ5 ͼj"><div class="cm-scroller"><div class="cm-content q9tKkq_readonly"><span class="ͼe">device</span><span> </span><span class="ͼ8">=</span><span> </span><span class="ͼc">"cuda"</span><span> </span><span class="ͼ8">if</span><span> </span><span class="ͼe">torch</span><span class="ͼ8">.</span><span>cuda</span><span class="ͼ8">.</span><span>is_available() </span><span class="ͼ8">else</span><span> </span><span class="ͼc">"cpu"</span><br><span class="ͼe">model</span><span> </span><span class="ͼ8">=</span><span> </span><span class="ͼe">model</span><span class="ͼ8">.</span><span>to(</span><span class="ͼe">device</span><span>)</span><br><span class="ͼe">x</span><span> </span><span class="ͼ8">=</span><span> </span><span class="ͼe">x</span><span class="ͼ8">.</span><span>to(</span><span class="ͼe">device</span><span>)</span></div></div></div></div></div></div></div></div><div class=""><div class=""></div></div></div></div></div></pre>
<p data-start="4714" data-end="4763">GPU = massive speed improvement for large models.</p>
<hr data-start="4765" data-end="4768">
<h1 data-start="4770" data-end="4800">🧠 Dynamic Computation Graph</h1>
<p data-start="4802" data-end="4869">Unlike TensorFlow (old versions), PyTorch uses a <strong data-start="4851" data-end="4868">dynamic graph</strong>.</p>
<p data-start="4871" data-end="4882">This means:</p>
<ul data-start="4884" data-end="4963">
<li data-start="4884" data-end="4917">
<p data-start="4886" data-end="4917">The graph is built as code runs</p>
</li>
<li data-start="4918" data-end="4936">
<p data-start="4920" data-end="4936">Easier debugging</p>
</li>
<li data-start="4937" data-end="4963">
<p data-start="4939" data-end="4963">Feels like normal Python</p>
</li>
</ul>
<hr data-start="4965" data-end="4968">
<h1 data-start="4970" data-end="5000">📦 Saving and Loading Models</h1>
<h2 data-start="5002" data-end="5015">Save model</h2>
<pre class="overflow-visible! px-0!" data-start="5017" data-end="5074"><div class="relative w-full my-4"><div class=""><div class="relative"><div class="h-full min-h-0 min-w-0"><div class="h-full min-h-0 min-w-0"><div class="border corner-superellipse/1.1 border-token-border-light bg-token-bg-elevated-secondary rounded-3xl"><div class="pointer-events-none absolute inset-x-4 top-12 bottom-4"><div class="pointer-events-none sticky z-40 shrink-0 z-1!"><div class="sticky bg-token-border-light"></div></div></div><div class="pointer-events-none absolute inset-x-px top-6 bottom-6"><div class="sticky z-1!"><div class="bg-token-bg-elevated-secondary sticky"></div></div></div><div class="corner-superellipse/1.1 rounded-3xl bg-token-bg-elevated-secondary"><div class="relative z-0 flex max-w-full"><div id="code-block-viewer" dir="ltr" class="q9tKkq_viewer cm-editor z-10 light:cm-light dark:cm-light flex h-full w-full flex-col items-stretch ͼ5 ͼj"><div class="cm-scroller"><div class="cm-content q9tKkq_readonly"><span class="ͼe">torch</span><span class="ͼ8">.</span><span>save(</span><span class="ͼe">model</span><span class="ͼ8">.</span><span>state_dict(), </span><span class="ͼc">"model.pth"</span><span>)</span></div></div></div></div></div></div></div></div><div class=""><div class=""></div></div></div></div></div></pre>
<h2 data-start="5076" data-end="5089">Load model</h2>
<pre class="overflow-visible! px-0!" data-start="5091" data-end="5164"><div class="relative w-full my-4"><div class=""><div class="relative"><div class="h-full min-h-0 min-w-0"><div class="h-full min-h-0 min-w-0"><div class="border corner-superellipse/1.1 border-token-border-light bg-token-bg-elevated-secondary rounded-3xl"><div class="pointer-events-none absolute inset-x-4 top-12 bottom-4"><div class="pointer-events-none sticky z-40 shrink-0 z-1!"><div class="sticky bg-token-border-light"></div></div></div><div class="pointer-events-none absolute inset-x-px top-6 bottom-6"><div class="sticky z-1!"><div class="bg-token-bg-elevated-secondary sticky"></div></div></div><div class="corner-superellipse/1.1 rounded-3xl bg-token-bg-elevated-secondary"><div class="relative z-0 flex max-w-full"><div id="code-block-viewer" dir="ltr" class="q9tKkq_viewer cm-editor z-10 light:cm-light dark:cm-light flex h-full w-full flex-col items-stretch ͼ5 ͼj"><div class="cm-scroller"><div class="cm-content q9tKkq_readonly"><span class="ͼe">model</span><span class="ͼ8">.</span><span>load_state_dict(</span><span class="ͼe">torch</span><span class="ͼ8">.</span><span>load(</span><span class="ͼc">"model.pth"</span><span>))</span><br><span class="ͼe">model</span><span class="ͼ8">.</span><span>eval()</span></div></div></div></div></div></div></div></div><div class=""><div class=""></div></div></div></div></div></pre>
<hr data-start="5166" data-end="5169">
<h1 data-start="5171" data-end="5191">🧪 Evaluation Mode</h1>
<pre class="overflow-visible! px-0!" data-start="5193" data-end="5269"><div class="relative w-full my-4"><div class=""><div class="relative"><div class="h-full min-h-0 min-w-0"><div class="h-full min-h-0 min-w-0"><div class="border corner-superellipse/1.1 border-token-border-light bg-token-bg-elevated-secondary rounded-3xl"><div class="pointer-events-none absolute inset-x-4 top-12 bottom-4"><div class="pointer-events-none sticky z-40 shrink-0 z-1!"><div class="sticky bg-token-border-light"></div></div></div><div class="pointer-events-none absolute inset-x-px top-6 bottom-6"><div class="sticky z-1!"><div class="bg-token-bg-elevated-secondary sticky"></div></div></div><div class="corner-superellipse/1.1 rounded-3xl bg-token-bg-elevated-secondary"><div class="relative z-0 flex max-w-full"><div id="code-block-viewer" dir="ltr" class="q9tKkq_viewer cm-editor z-10 light:cm-light dark:cm-light flex h-full w-full flex-col items-stretch ͼ5 ͼj"><div class="cm-scroller"><div class="cm-content q9tKkq_readonly"><span class="ͼe">model</span><span class="ͼ8">.</span><span>eval()</span><br><br><span class="ͼ8">with</span><span> </span><span class="ͼe">torch</span><span class="ͼ8">.</span><span>no_grad():</span><br><span>    </span><span class="ͼe">predictions</span><span> </span><span class="ͼ8">=</span><span> </span><span class="ͼe">model</span><span>(</span><span class="ͼe">x</span><span>)</span></div></div></div></div></div></div></div></div><div class=""><div class=""></div></div></div></div></div></pre>
<p data-start="5271" data-end="5313">Prevents gradient tracking during testing.</p>
<hr data-start="5315" data-end="5318">
<h1 data-start="5320" data-end="5341">📈 Common Use Cases</h1>
<ul data-start="5343" data-end="5465">
<li data-start="5343" data-end="5365">
<p data-start="5345" data-end="5365">Image classification</p>
</li>
<li data-start="5366" data-end="5386">
<p data-start="5368" data-end="5386">Speech recognition</p>
</li>
<li data-start="5387" data-end="5417">
<p data-start="5389" data-end="5417">Large Language Models (LLMs)</p>
</li>
<li data-start="5418" data-end="5442">
<p data-start="5420" data-end="5442">Reinforcement learning</p>
</li>
<li data-start="5443" data-end="5465">
<p data-start="5445" data-end="5465">Research prototyping</p>
</li>
</ul>
<hr data-start="5467" data-end="5470">
<h1 data-start="5472" data-end="5490">🗺 Learning Path</h1>
<p data-start="5492" data-end="5526">Beginner → Intermediate → Advanced</p>
<h3 data-start="5528" data-end="5540">Beginner</h3>
<ul data-start="5541" data-end="5593">
<li data-start="5541" data-end="5550">
<p data-start="5543" data-end="5550">Tensors</p>
</li>
<li data-start="5551" data-end="5561">
<p data-start="5553" data-end="5561">Autograd</p>
</li>
<li data-start="5562" data-end="5577">
<p data-start="5564" data-end="5577">Linear models</p>
</li>
<li data-start="5578" data-end="5593">
<p data-start="5580" data-end="5593">Training loop</p>
</li>
</ul>
<h3 data-start="5595" data-end="5611">Intermediate</h3>
<ul data-start="5612" data-end="5667">
<li data-start="5612" data-end="5618">
<p data-start="5614" data-end="5618">CNNs</p>
</li>
<li data-start="5619" data-end="5626">
<p data-start="5621" data-end="5626">LSTMs</p>
</li>
<li data-start="5627" data-end="5644">
<p data-start="5629" data-end="5644">Custom datasets</p>
</li>
<li data-start="5645" data-end="5667">
<p data-start="5647" data-end="5667">Model saving/loading</p>
</li>
</ul>
<h3 data-start="5669" data-end="5681">Advanced</h3>
<ul data-start="5682" data-end="5750">
<li data-start="5682" data-end="5696">
<p data-start="5684" data-end="5696">Transformers</p>
</li>
<li data-start="5697" data-end="5719">
<p data-start="5699" data-end="5719">Distributed training</p>
</li>
<li data-start="5720" data-end="5737">
<p data-start="5722" data-end="5737">Mixed precision</p>
</li>
<li data-start="5738" data-end="5750">
<p data-start="5740" data-end="5750">Deployment</p>
</li>
</ul>
<hr data-start="5752" data-end="5755">
<h1 data-start="5757" data-end="5790">🎯 Why Researchers Love PyTorch</h1>
<ul data-start="5792" data-end="5936">
<li data-start="5792" data-end="5812">
<p data-start="5794" data-end="5812">Pythonic and clean</p>
</li>
<li data-start="5813" data-end="5829">
<p data-start="5815" data-end="5829">Easy debugging</p>
</li>
<li data-start="5830" data-end="5848">
<p data-start="5832" data-end="5848">Strong community</p>
</li>
<li data-start="5849" data-end="5892">
<p data-start="5851" data-end="5892">Works well with NumPy, Matplotlib, Pandas</p>
</li>
<li data-start="5893" data-end="5936">
<p data-start="5895" data-end="5936">HuggingFace &amp; modern AI tools built on it</p>
</li>
</ul>
<hr data-start="5938" data-end="5941">
<h1 data-start="5943" data-end="5963">🏀 Final Intuition</h1>
<p data-start="5965" data-end="5999">Training a neural network is like:</p>
<p data-start="6001" data-end="6045">Practice → Measure Mistake → Adjust → Repeat</p>
<p data-start="6047" data-end="6127">PyTorch automates the math and gives you the tools to build powerful AI systems.</p><!--EndFragment-->
</body>
</html>