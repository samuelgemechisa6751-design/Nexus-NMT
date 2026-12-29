<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>Nexus NMT — English ⇄ Amharic Translation</title>
  <style>
    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
      font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif;
    }

    body {
      display: flex;
      min-height: 100vh;
      background: linear-gradient(180deg, #eef6ff 0%, #f8fbff 60%, #e6f2ff 100%);
      color: #0f172a;
    }

    /* ---------------- SIDEBAR ---------------- */
    .sidebar {
      width: 240px;
      background: linear-gradient(180deg, #071936 0%, #0a254d 60%, #06152c 100%);
      color: #fff;
      padding: 24px 16px;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      border-right: 1px solid rgba(255,255,255,0.08);
    }

    .brand {
      text-align: center;
      margin-bottom: 24px;
    }

    .brand-circle {
      width: 72px;
      height: 72px;
      margin: 0 auto 12px;
      border-radius: 50%;
      background: radial-gradient(circle at 30% 30%, #60a5fa, #1d4ed8 65%, #1e1b4b);
      display: flex;
      align-items: center;
      justify-content: center;
      box-shadow: 0 0 22px rgba(59, 130, 246, 0.55);
      font-size: 34px;
    }

    .brand h2 {
      font-size: 20px;
      font-weight: 800;
      letter-spacing: 0.3px;
    }

    .brand h2 span {
      color: #38bdf8;
    }

    .brand p {
      font-size: 11px;
      color: #cbd5e1;
      margin-top: 6px;
      line-height: 1.4;
    }

    .nav {
      display: flex;
      flex-direction: column;
      gap: 8px;
      margin-top: 10px;
    }

    .nav a {
      display: flex;
      align-items: center;
      gap: 10px;
      padding: 11px 14px;
      border-radius: 12px;
      text-decoration: none;
      color: #cbd5e1;
      font-size: 14px;
      font-weight: 600;
      transition: 0.2s;
    }

    .nav a.active,
    .nav a:hover {
      background: linear-gradient(90deg, #2563eb, #7c3aed);
      color: #fff;
      box-shadow: 0 4px 14px rgba(37, 99, 235, 0.35);
    }

    .nav-dot {
      width: 10px;
      height: 10px;
      border-radius: 50%;
      background: #334155;
      display: inline-block;
    }

    .nav a.active .nav-dot {
      background: #fff;
    }

    .epoch-card {
      margin-top: 24px;
      padding: 14px;
      border-radius: 14px;
      background: rgba(15, 23, 42, 0.72);
      border: 1px solid rgba(250, 204, 21, 0.35);
      text-align: center;
    }

    .epoch-card .status {
      color: #facc15;
      font-weight: 800;
      font-size: 13px;
    }

    .epoch-card .step {
      color: #e2e8f0;
      font-size: 12px;
      margin-top: 4px;
    }

    .ethiopia-flag {
      margin-top: 16px;
      height: 10px;
      border-radius: 6px;
      background: linear-gradient(90deg, #078930 33%, #fcdd09 33% 66%, #da121a 66%);
    }

    /* ---------------- MAIN AREA ---------------- */
    .main {
      flex: 1;
      padding: 20px 28px;
      display: flex;
      flex-direction: column;
      gap: 18px;
      overflow-y: auto;
    }

    /* Unified Top Bar (Matches Banner Design) */
    .top-bar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 10px 18px;
      border-radius: 14px;
      background: linear-gradient(90deg, #e0f2fe 0%, #f0f9ff 50%, #dbeafe 100%);
      border: 1px solid #bae6fd;
      box-shadow: 0 3px 10px rgba(37, 99, 235, 0.08);
    }

    .status-pill {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 6px 14px;
      border-radius: 999px;
      background: linear-gradient(90deg, #dcfce7, #bbf7d0);
      color: #166534;
      font-weight: 800;
      font-size: 13px;
      border: 1px solid #86efac;
    }

    .owner-box {
      display: flex;
      align-items: center;
      gap: 10px;
      background: #0f172a;
      color: #fff;
      padding: 6px 14px 6px 8px;
      border-radius: 999px;
      box-shadow: 0 4px 12px rgba(15, 23, 42, 0.18);
    }

    .owner-avatar {
      width: 32px;
      height: 32px;
      border-radius: 50%;
      background: linear-gradient(135deg, #38bdf8, #6366f1);
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 12px;
      font-weight: 800;
    }

    .owner-text strong {
      display: block;
      font-size: 12px;
      line-height: 1.1;
    }

    .owner-text span {
      font-size: 10px;
      color: #94a3b8;
    }

    /* ---------------- BANNER ---------------- */
    .banner {
      position: relative;
      overflow: hidden;
      border-radius: 18px;
      padding: 26px 30px;
      background: linear-gradient(180deg, #bae6fd 0%, #dbeafe 42%, #86efac 43%, #22c55e 100%);
      border: 1px solid #93c5fd;
      box-shadow: 0 8px 24px rgba(37, 99, 235, 0.12);
      min-height: 170px;
      display: flex;
      flex-direction: column;
      justify-content: center;
    }

    .banner h1 {
      font-size: 34px;
      font-weight: 900;
      background: linear-gradient(90deg, #1d4ed8, #7c3aed);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
      margin-bottom: 10px;
    }

    .banner .sub1 {
      font-size: 17px;
      font-weight: 800;
      color: #0f172a;
    }

    .banner .sub2 {
      font-size: 13px;
      font-weight: 600;
      color: #1e293b;
      margin-top: 4px;
    }

    .banner-tagline {
      position: absolute;
      right: 26px;
      top: 50%;
      transform: translateY(-50%);
      text-align: right;
      font-size: 13px;
      font-weight: 800;
      font-style: italic;
      color: #ffffff;
      text-shadow: 0 2px 6px rgba(0,0,0,0.35);
      line-height: 1.35;
    }

    .banner-flag {
      position: absolute;
      right: 20px;
      bottom: 14px;
      width: 130px;
      height: 12px;
      border-radius: 6px;
      background: linear-gradient(90deg, #078930 33%, #fcdd09 33% 66%, #da121a 66%);
      box-shadow: 0 2px 6px rgba(0,0,0,0.2);
    }

    /* ---------------- TRANSLATION PANEL ---------------- */
    .panel {
      background: #ffffff;
      border-radius: 18px;
      padding: 22px 26px;
      border: 1px solid #dbeafe;
      box-shadow: 0 8px 24px rgba(15, 23, 42, 0.06);
    }

    .direction-row {
      display: flex;
      justify-content: center;
      gap: 14px;
      margin-bottom: 22px;
    }

    .dir-btn {
      padding: 12px 28px;
      border-radius: 14px;
      border: 1px solid #cbd5e1;
      background: #f8fafc;
      color: #0f172a;
      font-weight: 700;
      font-size: 15px;
      cursor: pointer;
      transition: 0.2s;
    }

    .dir-btn.active {
      background: linear-gradient(90deg, #0284c7, #6366f1);
      color: #fff;
      border-color: transparent;
      box-shadow: 0 6px 18px rgba(59, 130, 246, 0.35);
    }

    .translate-grid {
      display: grid;
      grid-template-columns: 1fr 64px 1fr;
      gap: 18px;
      align-items: center;
    }

    .box-label {
      font-weight: 800;
      font-size: 14px;
      margin-bottom: 8px;
      display: flex;
      align-items: center;
      gap: 8px;
    }

    textarea {
      width: 100%;
      height: 140px;
      border-radius: 14px;
      border: 1.5px solid #cbd5e1;
      padding: 14px;
      font-size: 15px;
      resize: vertical;
      outline: none;
      background: #f8fafc;
      color: #0f172a;
    }

    textarea:focus {
      border-color: #2563eb;
      background: #fff;
      box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12);
    }

    .output-box {
      width: 100%;
      height: 140px;
      border-radius: 14px;
      border: 1.5px solid #cbd5e1;
      padding: 14px;
      font-size: 15px;
      background: #f1f5f9;
      color: #0f172a;
      overflow-y: auto;
      white-space: pre-wrap;
    }

    .counter {
      text-align: right;
      font-size: 12px;
      color: #64748b;
      margin-top: 4px;
    }

    .swap-btn {
      width: 52px;
      height: 52px;
      margin: 24px auto 0;
      border-radius: 50%;
      border: none;
      background: linear-gradient(135deg, #2563eb, #7c3aed);
      color: #fff;
      font-size: 20px;
      cursor: pointer;
      box-shadow: 0 6px 18px rgba(99, 102, 241, 0.4);
    }

    .action-row {
      display: flex;
      align-items: center;
      justify-content: flex-end;
      gap: 12px;
      margin-top: 18px;
    }

    .btn-translate {
      flex: 1;
      max-width: 260px;
      padding: 14px 22px;
      border: none;
      border-radius: 14px;
      background: linear-gradient(90deg, #0284c7, #6366f1);
      color: #fff;
      font-size: 16px;
      font-weight: 800;
      cursor: pointer;
      box-shadow: 0 6px 18px rgba(59, 130, 246, 0.35);
    }

    .btn-secondary {
      padding: 14px 22px;
      border-radius: 14px;
      border: 1px solid #cbd5e1;
      background: #fff;
      font-weight: 700;
      color: #0f172a;
      cursor: pointer;
    }

    @media (max-width: 900px) {
      body { flex-direction: column; }
      .sidebar { width: 100%; }
      .translate-grid { grid-template-columns: 1fr; }
      .swap-btn { margin: 0 auto; }
    }
  </style>
</head>
<body>

  <!-- SIDEBAR -->
  <aside class="sidebar">
    <div>
      <div class="brand">
        <div class="brand-circle">🧠</div>
        <h2>Nexus <span>NMT</span></h2>
        <p>Bridging Languages,<br>Connecting People</p>
      </div>

      <nav class="nav">
        <a href="#" class="active"><span class="nav-dot"></span> Dashboard</a>
        <a href="#"><span class="nav-dot"></span> ⇄ Translate</a>
        <a href="#"><span class="nav-dot"></span> Analytics</a>
        <a href="#"><span class="nav-dot"></span> Model Info</a>
        <a href="#"><span class="nav-dot"></span> Examples</a>
        <a href="#"><span class="nav-dot"></span> History</a>
        <a href="#"><span class="nav-dot"></span> Settings</a>
        <a href="#"><span class="nav-dot"></span> About</a>
      </nav>
    </div>

    <div>
      <div class="epoch-card">
        <div class="status">Epoch 5 Completed ✓</div>
        <div class="step">Step: 543,278<br>Fully Trained</div>
      </div>
      <div class="ethiopia-flag"></div>
    </div>
  </aside>

  <!-- MAIN -->
  <main class="main">

    <!-- UNIFIED TOP BAR -->
    <div class="top-bar">
      <div class="status-pill">✓ Model Status: Ready</div>
      <div class="owner-box">
        <div class="owner-avatar">SG</div>
        <div class="owner-text">
          <strong>Samuel Gemechisa</strong>
          <span>Project Owner</span>
        </div>
      </div>
    </div>

    <!-- BANNER -->
    <section class="banner">
      <h1>Nexus NMT</h1>
      <div class="sub1">English ⇄ Amharic Neural Machine Translation</div>
      <div class="sub2">A custom Transformer, trained from scratch</div>

      <div class="banner-tagline">
        One Model.<br>
        Two Languages.<br>
        A Connected World.
      </div>
      <div class="banner-flag"></div>
    </section>

    <!-- TRANSLATION PANEL -->
    <section class="panel">
      <div class="direction-row">
        <button class="dir-btn active" id="btn-en-am" onclick="setDirection('en-am')">
          🌐 English → Amharic
        </button>
        <button class="dir-btn" id="btn-am-en" onclick="setDirection('am-en')">
          ⇄ Amharic → English
        </button>
      </div>

      <div class="translate-grid">
        <div>
          <div class="box-label" id="input-label">🇬🇧 English Text</div>
          <textarea id="input-text" maxlength="200" placeholder="Type your English sentence here..." oninput="updateCounter()"></textarea>
          <div class="counter" id="counter">0/200</div>
        </div>

        <div>
          <button class="swap-btn" onclick="swapLanguages()" title="Swap">⇄</button>
        </div>

        <div>
          <div class="box-label" id="output-label">🇪🇹 Amharic Translation</div>
          <div class="output-box" id="output-text">Translation will appear here...</div>
        </div>
      </div>

      <!-- Action Row (No "Try: Hello, how are you?" sentence) -->
      <div class="action-row">
        <button class="btn-translate" onclick="translateText()">Translate</button>
        <button class="btn-secondary" onclick="clearText()">🗑 Clear</button>
        <button class="btn-secondary" onclick="downloadOutput()">⬇ Download</button>
      </div>
    </section>

  </main>

  <script>
    let direction = 'en-am';

    function setDirection(dir) {
      direction = dir;
      document.getElementById('btn-en-am').classList.toggle('active', dir === 'en-am');
      document.getElementById('btn-am-en').classList.toggle('active', dir === 'am-en');

      const inputLabel = document.getElementById('input-label');
      const outputLabel = document.getElementById('output-label');
      const inputText = document.getElementById('input-text');

      if (dir === 'en-am') {
        inputLabel.textContent = '🇬🇧 English Text';
        outputLabel.textContent = '🇪🇹 Amharic Translation';
        inputText.placeholder = 'Type your English sentence here...';
      } else {
        inputLabel.textContent = '🇪🇹 Amharic Text';
        outputLabel.textContent = '🇬🇧 English Translation';
        inputText.placeholder = 'Type your Amharic sentence here...';
      }
    }

    function swapLanguages() {
      setDirection(direction === 'en-am' ? 'am-en' : 'en-am');
      const out = document.getElementById('output-text').textContent;
      const inp = document.getElementById('input-text');
      if (out && out !== 'Translation will appear here...') {
        inp.value = out;
        document.getElementById('output-text').textContent = 'Translation will appear here...';
        updateCounter();
      }
    }

    function updateCounter() {
      const len = document.getElementById('input-text').value.length;
      document.getElementById('counter').textContent = `${len}/200`;
    }

    function translateText() {
      const text = document.getElementById('input-text').value.trim();
      if (!text) return;
      // Placeholder output — replace with your backend / model API call if connected
      document.getElementById('output-text').textContent = direction === 'en-am'
        ? `[Amharic translation for]: ${text}`
        : `[English translation for]: ${text}`;
    }

    function clearText() {
      document.getElementById('input-text').value = '';
      document.getElementById('output-text').textContent = 'Translation will appear here...';
      updateCounter();
    }

    function downloadOutput() {
      const text = document.getElementById('output-text').textContent;
      const blob = new Blob([text], { type: 'text/plain;charset=utf-8' });
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = 'nexus-nmt-translation.txt';
      a.click();
    }
  </script>
</body>
</html>
