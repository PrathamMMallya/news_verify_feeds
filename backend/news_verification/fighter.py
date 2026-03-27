from system_prompts import *
import models
import os
from dotenv import load_dotenv
from colorama import Fore, Style, init
from tavily_search import tavily_search
from preprocessor import Description
import warnings
from loguru import logger
warnings.filterwarnings("ignore")
init()  # Initialize colorama

class ClaimFighter:
    def __init__(self):
        current_dir = os.path.dirname(os.path.abspath(__file__))
        api_key_path = os.path.abspath(os.path.join(current_dir, "..", "..", "api.key"))
        load_dotenv(api_key_path)
        self.groq_key = os.getenv("GROQ_API_KEY")
        self.gemini_key = os.getenv("GEMINI_API_KEY")
        self.tavily_key = os.getenv("TAVILY_API_KEY")
        self.serp_key=os.getenv("SERP_API_KEY")
        if not self.groq_key or not self.gemini_key or not self.tavily_key:
            raise ValueError("Missing API Keys.")
        print("✅ All API keys are loaded successfully!")
        # Initialize model instances
        self.llama = models.LlamaChat(api_key=self.groq_key, system_prompt=LLAMA_SYSTEM_PROMPT)
        self.deepseek = models.DeepseekChat(api_key=self.groq_key, system_prompt=DEEPSEEK_SYSTEM_PROMPT)
        self.gemini_chat = models.GeminiChat(api_key=self.gemini_key, system_prompt=GEMINI_EXTRACTOR_SYSTEM_PROMPT)
        self.gemini_arbitrator = models.GeminiIntermediate(api_key=self.gemini_key, system_prompt=GEMINI_INTERMEDIATE_SYSTEM_PROMPT)
        self.output=dict()

    def extract_claims(self,message:dict)->dict:
        """
        INPUT
            message:str
        OUTPUT
            response :dict
                'claims':list[str] 
        '       questions':list[str]
        """
        logger.info("🔍 Extracting claims using Gemini...")
        chat_session = models.GeminiChat(api_key=self.gemini_key, system_prompt=GEMINI_EXTRACTOR_SYSTEM_PROMPT)
        response = chat_session.send_message(str(message))
        print(f"{Fore.MAGENTA}RESPONSE FROM CLAIM EXTRACTOR-GEMINI IS")
        print(response)
        Style.RESET_ALL
        return response

    def save_to_markdown(self, content, filename="static/claim_fighter_results.md", mode="a"):
        """
        Save content to a markdown file
        
        Args:
            content (str): Content to write to the file
            filename (str): Name of the markdown file
            mode (str): Write mode ('w' for write/overwrite, 'a' for append)
        """
        with open(filename, mode, encoding="utf-8") as md_file:
            md_file.write(content)
            
    def fight(self, response):
        markdown_content = "## Debate Results\n\n"
        for idx, claim in enumerate(response[0]["claims"][:3]):
            print(f"\n{Fore.YELLOW}=== CLAIM ({claim}) ==={Style.RESET_ALL}")
            markdown_content += f"### Claim: {claim}\n\n"
            claim_key = "claim" + str(idx)
            self.output[claim_key] = {'claim': claim}

            llama_response = claim
            round_num = 1
            status = True

            while status:
                # DeepSeek's Turn
                _, deepseek_response = self.deepseek.send_message(llama_response)
                print(f"\n{Fore.BLUE}=== DEEPSEEK (Round {round_num}) ==={Style.RESET_ALL}")
                print(f"Response: {deepseek_response}")
                markdown_content += f"#### Round {round_num}\n\n"
                markdown_content += f"**DeepSeek Response:**\n\n```\n{deepseek_response}\n```\n\n"

                if deepseek_response in [None, 'None', '', ' ']:
                    deepseek_response = "I don't know what to reply, my token limits have exceeded."
                deepseek_response = f"Claim is: {claim}\nOpponent's response: {deepseek_response}"

                # Llama's Turn
                llama_response = self.llama.send_message(deepseek_response)
                print(f"\n{Fore.RED}=== LLAMA (Round {round_num}) ==={Style.RESET_ALL}")
                print(f"Response: {llama_response}")
                markdown_content += f"**Llama Response:**\n\n```\n{llama_response}\n```\n\n"
                llama_response = f"Claim is: {claim}\nOpponent's response: {llama_response}"

                # Gemini (Arbitrator)
                gemini_response = self.gemini_arbitrator.send_message(
                    claim=claim,
                    llama_response=llama_response,
                    deepseek_response=deepseek_response
                )
                print(f"\n{Fore.GREEN}=== GEMINI (Round {round_num}) ==={Style.RESET_ALL}")
                print(f"Response: {gemini_response}")
                markdown_content += f"**Gemini Arbitrator:**\n\n```\n{gemini_response}\n```\n\n"
                status = gemini_response.get("status", False)

                self.output[claim_key][f'round{round_num}'] = {
                    'deepseek_response': deepseek_response,
                    'llama_response': llama_response,
                    'gemini_response': gemini_response,
                    'tavily_response': None
                }

                # Fact-check with Tavily
                if gemini_response.get("questions"):
                    sources = {}
                    markdown_content += "**Fact-Check Sources:**\n\n"
                    for question in gemini_response["questions"][:2]:
                        tavily_resp = tavily_search(query=question, max_results=1, TAVILY_API_KEY=self.tavily_key)
                        sources[question] = tavily_resp
                        markdown_content += f"- **Question:** {question}\n"
                        markdown_content += f"- **Source:** {tavily_resp}\n\n"
                    if sources:
                        sources_text = "\n\n".join([f"- {q}: {sources[q]}" for q in sources])
                        source_context = f"\n\n🔍 **Fact-Checked Sources:**\n{sources_text}"
                        llama_response += source_context
                        self.output[claim_key][f'round{round_num}']['tavily_response'] = sources

                markdown_content += f"---\n\n"
                round_num += 1

        # Save the fight results to markdown
        self.save_to_markdown(markdown_content)

        import json
        with open("output.json", "w", encoding="utf-8") as f:
            json.dump(self.output, f, ensure_ascii=False, indent=4)

        print(f"{Fore.GREEN}✅ Debate results successfully saved to markdown and output.json{Style.RESET_ALL}")
        return markdown_content
    
    
    def run_rss(self, prompt: str, rss_data: dict):
        try:
            import json
            from textblob import TextBlob
            from scipy.stats import ks_2samp
            from models.DeepseekModel import DeepseekChat
            from models.LlamaModel import LlamaChat

            # Put context into a markdown file header
            context_str = json.dumps(rss_data['headlines'], indent=2)
            markdown_header = "# RSS Multi-Agent Debate\n\n"
            markdown_header += f"## User Prompt\n{prompt}\n\n"
            markdown_header += "## RSS Sources\n"
            for url in rss_data.get('feed_urls', []):
                markdown_header += f"- {url}\n"
            markdown_header += "\n---\n\n"
            
            self.save_to_markdown(markdown_header, mode="w")

            claim_key = "claim0"
            self.output[claim_key] = {'claim': prompt}
            
            # Ground the debaters in the RSS context
            system_prompt = f"""You are a rigorous, competitive AI truth-seeker debating the validity of this claim: '{prompt}'.
You MUST base all your arguments strictly on the following Live News Context:
{context_str}

CRITICAL RULES:
1. Do NOT suggest checking other websites, social media, or local authorities. You only have access to the provided context.
2. If the context contains the answer or validates the claim, assert it aggressively.
3. If your opponent ignores the context or hallucinates, attack their logic."""

            tmp_deepseek = DeepseekChat(self.groq_key, system_prompt=system_prompt)
            tmp_llama = LlamaChat(self.groq_key, system_prompt=system_prompt)

            markdown_content = "## Debate Results\n\n"
            round_num = 1
            status = True

            llama_scores = []
            deepseek_scores = []
            
            llama_response = None

            while status and round_num <= 3:
                # DeepSeek's Turn
                if round_num == 1:
                    ds_prompt = f"State your initial stance on the claim: '{prompt}'. Does the live news context support it?"
                else:
                    ds_prompt = f"My opponent LLaMA argued: '{llama_response}'. Provide your counter-argument based strictly on the news context."
                    
                _, deepseek_response = tmp_deepseek.send_message(ds_prompt)
                if deepseek_response in [None, 'None', '', ' ']:
                    deepseek_response = "I have exceeded my token limits or failed to parse the context."
                
                # Record Sentiment
                ds_sentiment = float(TextBlob(deepseek_response).sentiment.polarity)
                deepseek_scores.append(ds_sentiment)

                print(f"\n{Fore.BLUE}=== DEEPSEEK (Round {round_num}) ==={Style.RESET_ALL}\n{deepseek_response}")
                markdown_content += f"#### Round {round_num}\n\n**DeepSeek:**\n```\n{deepseek_response}\n```\n"

                ll_prompt = f"My opponent DeepSeek argued: '{deepseek_response}'. What is your counter-argument? Remember you must strictly use our News Context to prove them wrong or agree."

                # Llama's Turn
                llama_response = tmp_llama.send_message(ll_prompt)
                if llama_response in [None, 'None', '', ' ']:
                    llama_response = "I have exceeded my token limits."
                    
                # Record Sentiment
                ll_sentiment = float(TextBlob(llama_response).sentiment.polarity)
                llama_scores.append(ll_sentiment)

                print(f"\n{Fore.RED}=== LLAMA (Round {round_num}) ==={Style.RESET_ALL}\n{llama_response}")
                markdown_content += f"**Llama:**\n```\n{llama_response}\n```\n"

                # Arbitrator
                try:
                    import time
                    gemini_response = self.gemini_arbitrator.send_message(
                        claim=prompt,
                        llama_response=llama_response,
                        deepseek_response=deepseek_response
                    )
                    time.sleep(2)
                except Exception as e:
                    if "429" in str(e):
                        gemini_response = {"status": 1, "reasoning": "Gemini API rate limit reached. Proceeding to next round without arbitration."}
                        print(f"\n{Fore.YELLOW}=== GEMINI (Rate Limit Exception) ==={Style.RESET_ALL}\nRate limit hit. Continuing debate purely between DeepSeek and LLaMA.")
                    else:
                        raise e

                print(f"\n{Fore.GREEN}=== GEMINI (Round {round_num}) ==={Style.RESET_ALL}")
                markdown_content += f"**Gemini Arbitrator:**\n```json\n{json.dumps(gemini_response, indent=2)}\n```\n"
                
                # Retrieve status from gemini response dict safely
                s_val = gemini_response.get("status", 0) if isinstance(gemini_response, dict) else 0
                status = s_val == 1

                # Stats Calculation
                stats_str = f"DeepSeek Sentiment Polarity: {ds_sentiment:.2f} | LLaMA Sentiment Polarity: {ll_sentiment:.2f}"
                if len(llama_scores) > 1:
                    ks_stat, p_value = ks_2samp(llama_scores, deepseek_scores)
                    stats_str += f" | KS Statistic: {ks_stat:.2f} (p-value: {p_value:.2f})"
                
                markdown_content += f"**Round Stats (Distribution & Divergence):** {stats_str}\n---\n\n"
                
                self.output[claim_key][f'round{round_num}'] = {
                    'deepseek_response': deepseek_response,
                    'llama_response': llama_response,
                    'gemini_response': str(gemini_response),
                    'stats': stats_str
                }
                round_num += 1

            self.save_to_markdown(markdown_content)
            
            # Create output.json structure suitable for knowledge graph
            final_output = {
                "inputs": {"prompt": prompt},
                "descr": {"rss_sources": ", ".join(rss_data.get('categories', []))}
            }
            final_output.update(self.output)

            with open("output.json", "w", encoding="utf-8") as f:
                json.dump(final_output, f, ensure_ascii=False, indent=4)
            
            print(f"{Fore.GREEN}✅ Debate results saved to output.json{Style.RESET_ALL}")
            return markdown_content

        except Exception as e:
            logger.exception("❌ An error occurred in run_rss()")
            error_md = f"\n\n## Error\n\n```\n{str(e)}\n```\n"
            self.save_to_markdown(error_md)
            return None

    def run(self, inputs: dict):
        try:
            from preprocessor import Description
            # Initialize markdown file with header and user inputs
            markdown_header = "# ClaimFighter Results\n\n"
            markdown_header += "## User Inputs\n\n"
            for key, value in inputs.items():
                if value:
                    markdown_header += f"- **{key.upper()}**: {value}\n"
            markdown_header += "\n---\n\n"
            self.save_to_markdown(markdown_header, mode="w")

            # Process inputs
            logger.info("🧠 Preprocessing inputs...")
            desc = Description(self.tavily_key,self.gemini_key,self.serp_key)
            results = desc.process(inputs)
            self.output['inputs'] = inputs
            self.output['descr'] = results
            print(f"{Fore.CYAN}✔️ Successfully preprocessed everything{Style.RESET_ALL}")

            # Add preprocessed results to markdown
            preprocessed_md = "## Preprocessed Content\n\n"
            for key, value in results.items():
                print(f"{Fore.CYAN}Processed {key.upper()} input:{Style.RESET_ALL}\n{'-' * 40}\n{value}\n")
                preprocessed_md += f"### {key.upper()} Content\n\n```\n{value}\n```\n\n"
            preprocessed_md += "---\n\n"
            self.save_to_markdown(preprocessed_md)
            print("*" * 50)

            # Extract claims
            claims = self.extract_claims(results)
            claims_md = "## Extracted Claims\n\n"
            claims_md += f"```\n{claims}\n```\n\n"
            self.save_to_markdown(claims_md)

            # Run the debate
            self.fight(claims)

            print(f"\n{Fore.GREEN}🏁 Results saved to claim_fighter_results.md{Style.RESET_ALL}")

        except Exception as e:
            logger.exception("❌ An error occurred in run()")
            error_md = f"\n\n## Error\n\n```\n{str(e)}\n```\n"
            self.save_to_markdown(error_md)

if __name__ == "__main__":
    fighter = ClaimFighter()
    input_data = {
        "text": "Donald trump has purposefully increased tarrifs to show he is greater than other countries",
        #"image": r"../data/donaldTarrifs/donald.jpg",
        "video":None,
        "audio": r"../data/donaldTarrifs/donald_shrinked.mp3",
        "url": f"https://www.firstpost.com/explainers/donald-trump-liberation-day-tariff-90-day-pause-explained-13878689.html"
    }
    fighter.run(input_data)