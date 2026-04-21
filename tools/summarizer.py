from transformers import AutoTokenizer, AutoModelForCausalLM
from CONFIG import CONFIG, AGENT_GENERATION_CONFIG

class SummarizerTool:
    """Summarizer Tool: Extracts concise or detailed summaries from text (retrieval results, long documents, etc.).
    Function: Condense text information to help Agent process long content efficiently."""
    
    def __init__(self):
        # Initialize LLM and Tokenizer (reuse 7B open-weight instruct LLM from Part 1)
        self.tokenizer = AutoTokenizer.from_pretrained(
            CONFIG["llm_model_name"],
            local_files_only=True,
            trust_remote_code=True  # Required for Qwen model
        )
        self.llm = AutoModelForCausalLM.from_pretrained(
            CONFIG["llm_model_name"],
            quantization_config=CONFIG["quantization_config"],
            device_map=CONFIG["device_map"],
            local_files_only=True,
            trust_remote_code=True
        )
        # Bind generation configuration to avoid redundant parameter warnings
        self.llm.generation_config = AGENT_GENERATION_CONFIG

    def _split_long_text(self, text: str, max_tokens: int = 800):
        """Split long text into chunks to avoid exceeding LLM input length"""
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        # Split tokens into chunks of max_tokens
        token_chunks = [tokens[i:i+max_tokens] for i in range(0, len(tokens), max_tokens)]
        # Convert token chunks back to text
        text_chunks = [self.tokenizer.decode(chunk, skip_special_tokens=True) for chunk in token_chunks]
        return text_chunks

    def run(self, text: str, summary_type: str = "concise"):
        """
        Agent call interface: Execute text summarization.
        :param text: Text to be summarized (retrieval results, long documents, etc.)
        :param summary_type: Summary type: "concise" (1-2 sentences) or "detailed" (3-5 sentences)
        :return: Dict with summary results and metadata
        """
        # Handle long text (split if exceeds max input length)
        text_chunks = self._split_long_text(text)
        chunk_summaries = []
        
        for chunk in text_chunks:
            # Build prompt (instruction-based, adapted to 7B instruct LLM)
            prompt = f"""
            Please generate a {summary_type} summary of the following text. Follow these requirements:
            1. Retain all core information and key details, do not omit critical content.
            2. Use concise language, clear logic, and do not add extra information.
            3. Strictly base the summary on the input text, do not fabricate content.
            4. If the text is short (less than 100 words), return the original text directly.

            Input text: {chunk}
            {summary_type.capitalize()} summary:
            """
            # Generate summary using LLM
            inputs = self.tokenizer(prompt, return_tensors="pt").to(CONFIG["device_map"])
            outputs = self.llm.generate(**inputs)
            # Decode output and remove prompt
            chunk_summary = self.tokenizer.decode(
                outputs[0],
                skip_special_tokens=True
            ).replace(prompt, "").strip()
            chunk_summaries.append(chunk_summary)
        
        # Merge chunk summaries (if multiple chunks)
        final_summary = " ".join(chunk_summaries) if len(chunk_summaries) > 1 else chunk_summaries[0]
        
        # Return standardized results
        return {
            "tool_name": "SummarizerTool",
            "input_text": text[:100] + "..." if len(text) > 100 else text,  # Truncate long input for readability
            "input_text_length": len(text),
            "summary_type": summary_type,
            "summary": final_summary,
            "metadata": {
                "split_chunks_count": len(text_chunks),
                "model_used": CONFIG["llm_model_name"],
                "max_tokens_per_chunk": 800
            }
        }

    def describe(self):
        """Tool description: For Agent's decision-making (expose tool function clearly)"""
        return (
            "SummarizerTool: Generates concise or detailed summaries of text (retrieval results, long documents, etc.). "
            "Use this tool when the task requires condensing long text, extracting core viewpoints, or processing content that is too long to use directly. "
            "Input: A text string to be summarized, and an optional summary type (concise/detailed). "
            "Output: A summary text and processing metadata (e.g., number of split chunks)."
        )