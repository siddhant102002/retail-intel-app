import os
import json
from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()

client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))


def generate_response(query, retrieved_chunks):
    context = "\n\n".join([chunk.page_content for chunk in retrieved_chunks])

    prompt = f"""You are an AI business intelligence assistant.

Use the provided context to answer the user's question clearly and professionally.
Use markdown formatting — headers, bullet points, bold text, and tables where appropriate.

Context:
{context}

Question:
{query}

Answer:"""

    response = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=1500,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.content[0].text


def extract_dashboard_data(all_chunks):
    """Extract structured data from document chunks for dashboard visualisation."""

    # Take first 8 chunks for extraction — enough context without hitting token limits
    context = "\n\n".join([chunk.page_content for chunk in all_chunks[:8]])

    prompt = f"""You are a data extraction specialist. Analyse this business document and extract structured data for a dashboard.

Return ONLY a valid JSON object with NO markdown, NO backticks, NO explanation. Just raw JSON.

The JSON must follow this exact structure:
{{
  "document_type": "retail/fmcg/legal_tech/market_research/other",
  "title": "short title describing the document",
  "metrics": [
    {{"label": "metric name", "value": "number or text", "unit": "% or $ or x or empty string"}}
  ],
  "chart_bar": {{
    "title": "chart title",
    "labels": ["label1", "label2", "label3"],
    "values": [10, 20, 30]
  }},
  "chart_pie": {{
    "title": "chart title", 
    "labels": ["label1", "label2", "label3"],
    "values": [30, 40, 30]
  }},
  "key_companies": ["company1", "company2", "company3"],
  "top_insights": ["insight 1 in one sentence", "insight 2 in one sentence", "insight 3 in one sentence"]
}}

Rules:
- metrics: extract 4 real numbers from the document (market size, growth rate, market share, CAGR, penetration, etc)
- chart_bar: use real data from document (brand rankings, category performance, regional breakdown, etc)
- chart_pie: use real data from document (market share, segment split, category mix, etc)  
- key_companies: up to 5 company or brand names mentioned
- top_insights: exactly 3 key findings from the document
- If you cannot find real data for something, make a reasonable estimate based on context
- All values in charts must be numbers, not strings

Document:
{context}

JSON:"""

    response = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=1000,
        messages=[{"role": "user", "content": prompt}]
    )

    raw = response.content[0].text.strip()

    # Clean up any accidental markdown
    raw = raw.replace("```json", "").replace("```", "").strip()

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # Return a safe fallback if parsing fails
        return {
            "document_type": "other",
            "title": "Document Analysis",
            "metrics": [
                {"label": "Document processed", "value": "✓", "unit": ""},
                {"label": "Chunks extracted", "value": str(len(all_chunks)), "unit": ""},
            ],
            "chart_bar": {"title": "Data extracted", "labels": ["Section 1", "Section 2", "Section 3"], "values": [33, 33, 34]},
            "chart_pie": {"title": "Document split", "labels": ["Part 1", "Part 2", "Part 3"], "values": [33, 33, 34]},
            "key_companies": [],
            "top_insights": ["Document processed successfully", "Run analysis modes for detailed insights", "Use chat to ask specific questions"]
        }