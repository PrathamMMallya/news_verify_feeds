# News Verification : Multi-Agent Debate for News Verification

This is a real-time, multi-agent LLM verification pipeline that fact-checks user claims by dynamically extracting headlines from over 120 live RSS Feeds. Instead of relying on pre-trained static knowledge, it pits two powerful language models against each other in a rigorous, 3-round debate grounded strictly in live evidence to determine the veracity of any statement. 

## 🚀 Core Features

- **Live RSS Grounding (Zero-Shot Search)**: Instantly scrapes and aggregates 120+ live feeds across sources like Times of India (TOI), Hindustan Times (HT), and YouTube News Channels concurrently using a threaded Python architecture.
- **Algorithmic Contextual Scoring**: Relies on robust keyword intersection algorithms (rather than unpredictable LLMs) to mathematically score and extract the top 30 most relevant headlines across all live feeds to build context.
- **Multi-Agent Debate Arena**: Pits **DeepSeek** against **LLaMA** in an automated multi-round debate. Both open-source models are strictly grounded to the factual RSS context via deep system prompts to prevent hallucination.
- **Impartial Arbitration**: Employs **Google Gemini** as an automated moderator and arbitrator to evaluate logic and reason across the debate rounds.
- **Statistical Divergence Analysis**: Leverages natural language processing (`TextBlob`) to track the evolving sentiment polarity of both LLMs. At the end of the argument, the system applies a **Kolmogorov-Smirnov (KS) Test** (`scipy.stats.ks_2samp`) to statistically measure how far apart or convergent the models' logical distributions are.
- **Knowledge Graph Visualizer**: Fully exports the extracted entities, news context, and debate rounds into an `output.json` file, which seamlessly renders an interactive D3.js connection graph directly in the front-end UI.

## ⚙️ How the Pipeline Works

1. **User Input**: A user submits a claim, quote, or trending topic via the Flask Web UI.
2. **Concurrent Global Fetching**: The `RSSVerifier` triggers parallel execution to download thousands of live headlines from the pre-configured feed database and identifies the truth-bearing articles.
3. **Debate Iteration (ClaimFighter)**: 
   - **Round 1:** DeepSeek takes an initial adversarial stance based *purely* on the scraped contextual facts.
   - **Round 2-3:** LLaMA receives DeepSeek's argument and provides a hard-hitting, context-backed counter-argument. DeepSeek retaliates.
   - Gemini observes the battle and injects an objective moderation note on logical merits.
4. **Output & Visualization**: The system generates the Chat Interface UI, plots the mathematical KS distribution scores, and builds a clickable Knowledge Graph of the entire dispute.

## 🛠️ Tech Stack & Requirements
- **Backend**: Python (Flask)
- **Mathematical / NLP Stats**: `scipy`, `TextBlob`
- **RSS Parsing**: `feedparser`, `concurrent.futures`
- **LLM Wrappers**: External API hooks strictly tailored for `Groq` (handling DeepSeek/LLaMA) and `google-genai` (handling Gemini).
- **Frontend**: HTML/CSS/Vanilla JS with D3.js Graphing.

## 🚀 Getting Started (Local Setup)

Follow these steps to run the pipeline locally:

### 1. Clone the Repository
```bash
git clone https://github.com/PrathamMMallya/news_verify_feeds.git
cd news_verify_feeds
```

### 2. Set Up Virtual Environment & Dependencies
Navigate to the backend directory and install the required Python packages:
```bash
cd backend/news_verification
python -m venv news_verify
source news_verify/Scripts/activate  # (On Windows git bash)
pip install -r requirements.txt
```
*(Make sure dependencies like `feedparser`, `scipy`, `textblob`, `groq`, and `google-genai` are installed)*

### 3. Add Your API Keys
Create a `.env` file inside the `backend/news_verification/` folder and add your credentials:
```env
GROQ_API_KEY=your_groq_key_here
GEMINI_API_KEY=your_gemini_key_here
TAVILY_API_KEY= these 2 are not yet done
SERP_API_KEY= this also not done
```
> **Note:** Do not forget to generate a fresh Groq API key from their dashboard and place it here!

### 4. Run the Application
Start the Flask development server:
```bash
python app.py
```

### 5. Open Web Interface
Open your browser and navigate to the debate pipeline interface:
👉 `http://localhost:5000/rss`
