import os
from paperscraper.pubmed import get_and_dump_pubmed_papers
from paperscraper.arxiv import get_and_dump_arxiv_papers
from paperscraper.xrxiv.xrxiv_query import XRXivQuery
from paperscraper.pdf import save_pdf_from_dump
from paperscraper.get_dumps import biorxiv, medrxiv

output_dir = "./data2/elderly_care_pdfs"
os.makedirs(output_dir, exist_ok=True)
metadata_dir = os.path.join(output_dir, "metadata")
os.makedirs(metadata_dir, exist_ok=True)

elderly_care = [
    "elderly care", 
    "senior care", 
    "aging in place", 
    "independent living for seniors", 
    "home care for elderly", 
    "supporting older adults"
]

caregiving = [
    "caregiving", 
    "family caregiving", 
    "in-home caregiving", 
    "medical care for elderly", 
    "support for aging parents"
]
query = [elderly_care, caregiving]

pubmed_metadata = os.path.join(metadata_dir, "pubmed_elderly_care.jsonl")
arxiv_metadata = os.path.join(metadata_dir, "arxiv_elderly_care.jsonl")
biorxiv_metadata = os.path.join(metadata_dir, "biorxiv_elderly_care.jsonl")
medrxiv_metadata = os.path.join(metadata_dir, "medrxiv_elderly_care.jsonl")

api_keys_path = "None" 

def scrape_metadata():
    try:
        # Scrape PubMed
        print("Scraping PubMed...")
        get_and_dump_pubmed_papers(query, output_filepath=pubmed_metadata)
        print(f"PubMed metadata saved to {pubmed_metadata}")

        # Scrape arXiv
        print("Scraping arXiv...")
        get_and_dump_arxiv_papers(query, output_filepath=arxiv_metadata, backend='local')
        print(f"arXiv metadata saved to {arxiv_metadata}")

        # Download bioRxiv and medRxiv dumps
        print("Downloading bioRxiv dump...")
        biorxiv()
        print("Downloading medRxiv dump...")
        medrxiv()

        # Scrape bioRxiv
        print("Scraping bioRxiv...")
        querier = XRXivQuery('server_dumps/biorxiv.jsonl')
        querier.search_keywords(query, output_filepath=biorxiv_metadata)
        print(f"bioRxiv metadata saved to {biorxiv_metadata}")

        # Scrape medRxiv
        print("Scraping medRxiv...")
        querier = XRXivQuery('server_dumps/medrxiv.jsonl')
        querier.search_keywords(query, output_filepath=medrxiv_metadata)
        print(f"medRxiv metadata saved to {medrxiv_metadata}")

    except Exception as e:
        print(f"Error during metadata scraping: {e}")

def download_pdfs():
    try:
        # Download PDFs from PubMed
        print("Downloading PDFs from PubMed...")
        save_pdf_from_dump(pubmed_metadata, pdf_path=output_dir, key_to_save='doi', api_keys=api_keys_path)

        # Download PDFs from arXiv
        print("Downloading PDFs from arXiv...")
        save_pdf_from_dump(arxiv_metadata, pdf_path=output_dir, key_to_save='doi', api_keys=api_keys_path)

        # Download PDFs from bioRxiv
        print("Downloading PDFs from bioRxiv...")
        save_pdf_from_dump(biorxiv_metadata, pdf_path=output_dir, key_to_save='doi', api_keys=api_keys_path)

        # Download PDFs from medRxiv
        print("Downloading PDFs from medRxiv...")
        save_pdf_from_dump(medrxiv_metadata, pdf_path=output_dir, key_to_save='doi', api_keys=api_keys_path)

        print(f"PDFs saved to {output_dir}")

    except Exception as e:
        print(f"Error during PDF download: {e}")

# Main execution
if __name__ == "__main__":
    print("Starting PDF crawling for elderly care and caregiving...")
    scrape_metadata()
    download_pdfs()
    print("Crawling and downloading completed.")