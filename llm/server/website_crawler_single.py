import requests
from bs4 import BeautifulSoup
import json
import datetime
from urllib.parse import urljoin, urlparse
import time
import re
from typing import List, Dict, Optional

class WebCrawler:
    def __init__(self, delay: float = 1.0):
        """
        Initialize the web crawler
        
        Args:
            delay: Delay between requests in seconds to be respectful to servers
        """
        self.delay = delay
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        })
    
    def extract_article_data(self, url: str) -> Dict:
        """
        Extract article data from a given URL
        
        Args:
            url: The URL to scrape
            
        Returns:
            Dictionary containing article data
        """
        try:
            print(f"Crawling: {url}")
            response = self.session.get(url, timeout=10)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Extract title
            title = self._extract_title(soup)
            
            # Extract content
            content = self._extract_content(soup)
            
            # Extract author
            author = self._extract_author(soup)
            
            # Extract date
            date = self._extract_date(soup)
            
            # Extract tags/keywords
            tags = self._extract_tags(soup)
            
            # Extract meta description
            meta_description = self._extract_meta_description(soup)
            
            return {
                "url": url,
                "title": title,
                "content": content,
                "author": author,
                "date": date,
                "tags": tags,
                "meta_description": meta_description,
                "scraped_at": datetime.datetime.now().isoformat()
            }
            
        except requests.RequestException as e:
            print(f"Error fetching {url}: {e}")
            return self._empty_article_data(url, f"Request error: {e}")
        except Exception as e:
            print(f"Error processing {url}: {e}")
            return self._empty_article_data(url, f"Processing error: {e}")
    
    def _extract_title(self, soup: BeautifulSoup) -> str:
        """Extract article title"""
        # Try different title selectors
        selectors = [
            'h1',
            'title',
            '.page-title',
            '.article-title',
            '[property="og:title"]',
            '.entry-title'
        ]
        
        for selector in selectors:
            element = soup.select_one(selector)
            if element:
                title = element.get_text(strip=True) if selector != '[property="og:title"]' else element.get('content', '')
                if title:
                    return title
        
        return ""
    
    def _extract_content(self, soup: BeautifulSoup) -> str:
        """Extract main article content"""
        # Remove unwanted elements
        for element in soup.find_all(['script', 'style', 'nav', 'header', 'footer', 'aside']):
            element.decompose()
        
        # Try different content selectors
        content_selectors = [
            'article',
            '.content',
            '.article-content',
            '.post-content',
            '.entry-content',
            'main',
            '.main-content',
            '#content'
        ]
        
        for selector in content_selectors:
            content_element = soup.select_one(selector)
            if content_element:
                # Clean up the content
                content = content_element.get_text(separator=' ', strip=True)
                content = re.sub(r'\s+', ' ', content)  # Remove extra whitespace
                if len(content) > 100:  # Only return if substantial content
                    return content
        
        # Fallback: get all paragraphs
        paragraphs = soup.find_all('p')
        content = ' '.join([p.get_text(strip=True) for p in paragraphs])
        content = re.sub(r'\s+', ' ', content)
        
        return content
    
    def _extract_author(self, soup: BeautifulSoup) -> str:
        """Extract author information"""
        author_selectors = [
            '[rel="author"]',
            '.author',
            '.byline',
            '.post-author',
            '[property="article:author"]',
            '[name="author"]'
        ]
        
        for selector in author_selectors:
            element = soup.select_one(selector)
            if element:
                author = element.get_text(strip=True) if 'property' not in selector and 'name' not in selector else element.get('content', '')
                if author:
                    return author
        
        return ""
    
    def _extract_date(self, soup: BeautifulSoup) -> str:
        """Extract publication date"""
        date_selectors = [
            'time[datetime]',
            '[property="article:published_time"]',
            '[property="article:modified_time"]',
            '.date',
            '.published',
            '.post-date'
        ]
        
        for selector in date_selectors:
            element = soup.select_one(selector)
            if element:
                date = element.get('datetime') or element.get('content') or element.get_text(strip=True)
                if date:
                    return date
        
        return ""
    
    def _extract_tags(self, soup: BeautifulSoup) -> List[str]:
        """Extract tags or keywords"""
        tags = []
        
        # Try meta keywords
        keywords_meta = soup.find('meta', attrs={'name': 'keywords'})
        if keywords_meta:
            keywords = keywords_meta.get('content', '')
            tags.extend([tag.strip() for tag in keywords.split(',') if tag.strip()])
        
        # Try article tags
        tag_elements = soup.select('.tags a, .tag a, .categories a, .category a')
        for element in tag_elements:
            tag = element.get_text(strip=True)
            if tag and tag not in tags:
                tags.append(tag)
        
        return tags
    
    def _extract_meta_description(self, soup: BeautifulSoup) -> str:
        """Extract meta description"""
        # Try meta description
        meta_desc = soup.find('meta', attrs={'name': 'description'})
        if meta_desc:
            return meta_desc.get('content', '')
        
        # Try og:description
        og_desc = soup.find('meta', attrs={'property': 'og:description'})
        if og_desc:
            return og_desc.get('content', '')
        
        return ""
    
    def _empty_article_data(self, url: str, error: str = "") -> Dict:
        """Return empty article data structure"""
        return {
            "url": url,
            "title": "",
            "content": error,
            "author": "",
            "date": "",
            "tags": [],
            "meta_description": "",
            "scraped_at": datetime.datetime.now().isoformat()
        }
    
    def crawl_urls(self, urls: List[str]) -> List[Dict]:
        """
        Crawl multiple URLs and return article data
        
        Args:
            urls: List of URLs to crawl
            
        Returns:
            List of article data dictionaries
        """
        articles = []
        
        for url in urls:
            try:
                article_data = self.extract_article_data(url)
                articles.append(article_data)
                
                # Be respectful to servers
                time.sleep(self.delay)
                
            except Exception as e:
                print(f"Failed to process {url}: {e}")
                articles.append(self._empty_article_data(url, f"Failed to process: {e}"))
        
        return articles
    
    def save_to_json(self, articles: List[Dict], filename: str = "articles.json"):
        """
        Save articles to JSON file
        
        Args:
            articles: List of article data
            filename: Output filename
        """
        try:
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(articles, f, indent=2, ensure_ascii=False)
            print(f"Successfully saved {len(articles)} articles to {filename}")
        except Exception as e:
            print(f"Error saving to JSON: {e}")

def main():
    """Main function to run the crawler"""
    urls = [
        "https://www.cdc.gov/chronic-disease/prevention/index.html",
        "https://www.cdc.gov/vaccines-adults/reasons/index.html",
        "https://www.cdc.gov/caregiving/caring-for-yourself/index.html",
        "https://www.cdc.gov/sleep/about/index.html",
        "https://www.cdc.gov/falls/about/index.html",
        "https://www.cdc.gov/older-adult-drivers/about/index.html",
        "https://www.cdc.gov/respiratory-viruses/risk-factors/older-adults.html",
        "https://www.cdc.gov/still-going-strong/caregivers/index.html",
        "https://www.cdc.gov/caregiving/guidelines/index.html"
    ]

    # Initialize crawler
    crawler = WebCrawler(delay=2)  # 1 second delay between requests
    
    # Crawl the URLs
    print("Starting web crawling...")
    articles = crawler.crawl_urls(urls)
    
    # Save to JSON
    output_filename = f"articles_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    crawler.save_to_json(articles, output_filename)
    
    print(f"Crawling completed. Found {len(articles)} articles.")
    
    # Print summary
    for article in articles:
        print(f"\nURL: {article['url']}")
        print(f"Title: {article['title'][:100]}...")
        print(f"Content length: {len(article['content'])} characters")

if __name__ == "__main__":
    main()