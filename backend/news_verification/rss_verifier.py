import feedparser
import os
import json
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from feed_urls import FEEDS
from colorama import init, Fore, Style

init(autoreset=True)

# Define structured schemas for Gemini
class CategoryResponse(BaseModel):
    categories: list[str] = Field(description="List of 1 to 3 matching RSS feed category names that best fit the claim.")

class VerificationResponse(BaseModel):
    status: str = Field(description="Supports, Refutes, or Unverified")
    reasoning: str = Field(description="Detailed explanation based ONLY on the fetched news headlines. Quote relevant info.")

class RSSVerifier:
    def __init__(self):
        current_dir = os.path.dirname(os.path.abspath(__file__))
        api_key_path = os.path.abspath(os.path.join(current_dir, "..", "..", "api.key"))
        load_dotenv(api_key_path)
        self.gemini_key = os.getenv("GEMINI_API_KEY")
        if not self.gemini_key:
            raise ValueError("Missing GEMINI_API_KEY in api.key")
            
        self.client = genai.Client(api_key=self.gemini_key)
        self.model_name = "gemini-flash-latest"  # Flash for quick categorization/verification
        
        self.all_feeds = FEEDS

    def categorize_prompt(self, prompt: str) -> list[str]:
        """Categorize the user's prompt to find the most relevant TOI/HT feeds."""
        # Limiting listed categories in prompt so as not to overwhelm the token size too much,
        # but Gemini 1.5 Flash has a 1M context window so passing all keys is perfectly fine.
        categories_str = ', '.join(list(self.all_feeds.keys()))
        system_prompt = f"""
        You are an intelligent news classification assistant.
        Given a user's prompt or claim, identify up to 3 most relevant categories from the provided list.
        Available categories: {categories_str}.
        Return a list of exact category names. If none seem perfectly relevant, default to ['TOI - Top Stories', 'HT - Top News'].
        """
        
        config = types.GenerateContentConfig(
            temperature=0.3,
            system_instruction=[types.Part.from_text(text=system_prompt)],
            response_mime_type='application/json',
            response_schema=CategoryResponse
        )
        
        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=config
            )
            data = json.loads(response.text)
            chosen_cats = data.get("categories", ["TOI - Top Stories"])
            # Validate matching categories
            valid_cats = [c for c in chosen_cats if c in self.all_feeds]
            if not valid_cats:
                valid_cats = ["TOI - Top Stories"]
            return valid_cats
        except Exception as e:
            print(f"Error in categorize_prompt: {e}")
            return ["TOI - Top Stories"]

    def fetch_feed(self, url: str) -> list:
        """Fetch and parse top news stories from the RSS feed."""
        feed = feedparser.parse(url)
        items = []
        for entry in feed.entries[:10]:  # Get Top 10 headlines per feed to avoid context explosion
            items.append({
                "title": entry.get("title", ""),
                "description": entry.get("summary", ""),
                "link": entry.get("link", "")
            })
        return items

    def verify_claim(self, prompt: str) -> dict:
        """End-to-end verification pipeline."""
        # Step 1: Categorize prompt
        categories = self.categorize_prompt(prompt)
        
        # Step 2: Fetch RSS data for all matched categories
        feed_data = []
        feed_urls = []
        for cat in categories:
            url = self.all_feeds[cat]
            feed_urls.append(url)
            headlines = self.fetch_feed(url)
            # Annotate headlines with their source category
            for h in headlines:
                h["source_category"] = cat
            feed_data.extend(headlines)
            
        # Step 3: Verify the claim against the fetched data
        context_str = json.dumps(feed_data, indent=2)
        verify_prompt = f"""
        You are a factual verification assistant.
        User's claim or question: "{prompt}"
        
        Latest News Context from selected RSS feeds ({', '.join(categories)}):
        {context_str}
        
        Evaluate the user's claim strictly based on the provided news context. 
        State whether the news 'Supports', 'Refutes', or if it is 'Unverified' (if there is not enough info in these specific headlines).
        Provide your reasoning quoting relevant information.
        """
        
        config = types.GenerateContentConfig(
            temperature=0.3,
            response_mime_type='application/json',
            response_schema=VerificationResponse
        )
        
        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=verify_prompt,
                config=config
            )
            result = json.loads(response.text)
        except Exception as e:
            print(f"Error in verify_claim: {e}")
            result = {
                "status": "Error", 
                "reasoning": "Failed to analyze the headlines."
            }
            
        return {
            "categories": categories,
            "feed_urls": feed_urls,
            "headlines": feed_data,
            "verification": result
        }

    def get_context_only(self, prompt: str) -> dict:
        """Fetches categorized RSS context without running Gemini verification."""
        categories = self.categorize_prompt(prompt)
        
        feed_data = []
        feed_urls = []
        for cat in categories:
            url = self.all_feeds.get(cat)
            if url:
                feed_urls.append(url)
                headlines = self.fetch_feed(url)
                for h in headlines:
                    h["source_category"] = cat
                feed_data.extend(headlines)
                
        return {
            "categories": categories,
            "feed_urls": feed_urls,
            "headlines": feed_data
        }

    def get_context_only(self, prompt: str) -> dict:
        """Fetches all RSS feeds concurrently and returns the most relevant headlines based on the prompt."""
        import concurrent.futures
        import re
        
        all_headlines = []
        
        def fetch_category(cat_name, url):
            try:
                headlines = self.fetch_feed(url)
                for h in headlines:
                    h["source_category"] = cat_name
                    h["feed_url"] = url
                return headlines
            except Exception as e:
                print(f"Error fetching {cat_name}: {e}")
                return []

        print(f"{Fore.CYAN}Fetching all {len(self.all_feeds)} feeds concurrently...{Style.RESET_ALL}")
        with concurrent.futures.ThreadPoolExecutor(max_workers=30) as executor:
            future_to_url = {executor.submit(fetch_category, name, url): name for name, url in self.all_feeds.items()}
            for future in concurrent.futures.as_completed(future_to_url):
                all_headlines.extend(future.result())
        
        print(f"{Fore.GREEN}Fetched {len(all_headlines)} total headlines. Scoring against user claim...{Style.RESET_ALL}")

        # Simple keyword scoring
        stopwords = {'is', 'are', 'the', 'a', 'an', 'in', 'on', 'of', 'for', 'with', 'and', 'what', 'who', 'how', 'why', 'to', 'from', 'by', 'that', 'this', 'it'}
        prompt_words = set(re.findall(r'\b\w+\b', prompt.lower())) - stopwords
        
        scored_headlines = []
        for h in all_headlines:
            text = (h.get('title', '') + " " + h.get('description', '')).lower()
            h_words = set(re.findall(r'\b\w+\b', text))
            score = len(prompt_words.intersection(h_words))
            scored_headlines.append((score, h))
            
        # Sort by score descending
        scored_headlines.sort(key=lambda x: x[0], reverse=True)
        
        # Take the top 30
        top_headlines = [item for score, item in scored_headlines[:30] if score > 0]
        
        # If no strict keyword matches, fall back to general top 20 news
        if not top_headlines:
            print(f"{Fore.YELLOW}No exact keyword matches found. Falling back to top generalized context.{Style.RESET_ALL}")
            top_headlines = [item for score, item in scored_headlines[:20]]

        contributing_categories = set()
        contributing_urls = set()
        for h in top_headlines:
            contributing_categories.add(h['source_category'])
            contributing_urls.add(h['feed_url'])

        return {
            "categories": list(contributing_categories),
            "feed_urls": list(contributing_urls),
            "headlines": top_headlines
        }

if __name__ == "__main__":
    verifier = RSSVerifier()
    res = verifier.get_context_only("What are the latest business trends in India?")
    print(json.dumps(res, indent=2))
