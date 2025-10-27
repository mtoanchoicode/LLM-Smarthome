import requests
from bs4 import BeautifulSoup
import os
import json
import time
import csv
from urllib.parse import urljoin, urlparse
from datetime import datetime
import logging
from typing import Set, Dict, List
import re

class CaregiverCrawler:
    def __init__(self, base_delay=1, max_articles=100):
        """
        Initialize the crawler with rate limiting and configuration
        
        Args:
            base_delay: Delay between requests in seconds
            max_articles: Maximum number of articles to crawl per site
        """
        self.base_delay = base_delay
        self.max_articles = max_articles
        self.visited_urls: Set[str] = set()
        self.session = requests.Session()
        
        # Set up headers to mimic a real browser
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5',
            'Accept-Encoding': 'gzip, deflate',
            'Connection': 'keep-alive',
        })
        
        # Set up logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('crawler.log'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
        
        # Website configurations
        self.websites = {
            'caregiver': {
                'base_url': 'https://caregiver.com',
                'articles_url': 'https://caregiver.com/articles',
                'article_selectors': [
                    'a[href*="/articles/"]'
                ],
                'topic_selectors': [
                    'a[href*="/articles/"]'
                ]
            },
            'agingcare': {
                'base_url': 'https://www.agingcare.com',
                'topics_url': 'https://www.agingcare.com/topics',
                'article_selectors': [
                    'a[href*="/articles/"]'
                ],
                'topic_selectors': [
                    'a[href*="/topics/"]'
                ]
            }
        }

    def create_directories(self):
        """Create necessary directories for data storage"""
        base_dir = "data2"
        if not os.path.exists(base_dir):
            os.makedirs(base_dir)
        
        for site_name in self.websites.keys():
            site_dir = os.path.join(base_dir, site_name)
            if not os.path.exists(site_dir):
                os.makedirs(site_dir)
                
        self.logger.info("Created data2 directories")

    def get_page_content(self, url: str) -> BeautifulSoup:
        """
        Fetch and parse page content
        
        Args:
            url: URL to fetch
            
        Returns:
            BeautifulSoup object or None if failed
        """
        try:
            if url in self.visited_urls:
                return None
                
            self.logger.info(f"Fetching: {url}")
            response = self.session.get(url, timeout=10)
            response.raise_for_status()
            
            self.visited_urls.add(url)
            time.sleep(self.base_delay)  # Rate limiting
            
            return BeautifulSoup(response.content, 'html.parser')
            
        except requests.exceptions.RequestException as e:
            self.logger.error(f"Error fetching {url}: {str(e)}")
            return None

    def extract_article_links(self, soup: BeautifulSoup, base_url: str, selectors: List[str]) -> Set[str]:
        """
        Extract article links from a page
        
        Args:
            soup: BeautifulSoup object of the page
            base_url: Base URL of the website
            selectors: CSS selectors to find article links
            
        Returns:
            Set of article URLs
        """
        article_links = set()
        
        for selector in selectors:
            try:
                links = soup.select(selector)
                for link in links:
                    href = link.get('href')
                    if href:
                        full_url = urljoin(base_url, href)
                        if self.is_valid_article_url(full_url, base_url):
                            article_links.add(full_url)
            except Exception as e:
                self.logger.warning(f"Error with selector {selector}: {str(e)}")
                
        return article_links

    def is_valid_article_url(self, url: str, base_url: str) -> bool:
        """
        Check if URL is a valid article URL
        
        Args:
            url: URL to check
            base_url: Base URL of the website
            
        Returns:
            Boolean indicating if URL is valid
        """
        # Must be from the same domain
        if not url.startswith(base_url):
            return False
            
        # Skip certain file types and admin pages
        skip_patterns = [
            r'\.pdf$', r'\.jpg$', r'\.png$', r'\.gif$',
            r'/admin/', r'/wp-admin/', r'/login/',
            r'#', r'javascript:', r'mailto:'
        ]
        
        for pattern in skip_patterns:
            if re.search(pattern, url, re.IGNORECASE):
                return False
                
        return True

    def extract_article_data(self, soup: BeautifulSoup, url: str) -> Dict:
        """
        Extract article data from a page
        
        Args:
            soup: BeautifulSoup object of the article page
            url: URL of the article
            
        Returns:
            Dictionary containing article data
        """
        data = {
            'url': url,
            'title': '',
            'content': '',
            'author': '',
            'date': '',
            'tags': [],
            'meta_description': '',
            'scraped_at': datetime.now().isoformat()
        }
        
        # Extract title
        title_selectors = ['h1', '.entry-title', '.article-title', '.post-title', 'title']
        for selector in title_selectors:
            title_elem = soup.select_one(selector)
            if title_elem:
                data['title'] = title_elem.get_text().strip()
                break
        
        # Extract content
        content_selectors = [
            '.entry-content', '.article-content', '.post-content',
            '.content', 'article', '.main-content'
        ]
        for selector in content_selectors:
            content_elem = soup.select_one(selector)
            if content_elem:
                # Remove script and style elements
                for script in content_elem(["script", "style"]):
                    script.decompose()
                data['content'] = content_elem.get_text().strip()
                break
        
        # Extract author
        author_selectors = ['.author', '.by-author', '.post-author', '[rel="author"]']
        for selector in author_selectors:
            author_elem = soup.select_one(selector)
            if author_elem:
                data['author'] = author_elem.get_text().strip()
                break
        
        # Extract date
        date_selectors = ['.date', '.published', '.post-date', 'time[datetime]']
        for selector in date_selectors:
            date_elem = soup.select_one(selector)
            if date_elem:
                data['date'] = date_elem.get_text().strip() or date_elem.get('datetime', '')
                break
        
        # Extract tags
        tag_selectors = ['.tags a', '.categories a', '.post-tags a']
        for selector in tag_selectors:
            tag_elems = soup.select(selector)
            if tag_elems:
                data['tags'] = [tag.get_text().strip() for tag in tag_elems]
                break
        
        # Extract meta description
        meta_desc = soup.select_one('meta[name="description"]')
        if meta_desc:
            data['meta_description'] = meta_desc.get('content', '')
        
        return data

    def save_data(self, data: List[Dict], site_name: str):
        """
        Save scraped data to files
        
        Args:
            data: List of article data dictionaries
            site_name: Name of the website
        """
        site_dir = os.path.join("data2", site_name)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save as JSON
        json_file = os.path.join(site_dir, f"articles_{timestamp}.json")
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        # Save as CSV
        csv_file = os.path.join(site_dir, f"articles_{timestamp}.csv")
        if data:
            with open(csv_file, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=data[0].keys())
                writer.writeheader()
                writer.writerows(data)
        
        # Save summary
        summary_file = os.path.join(site_dir, f"summary_{timestamp}.txt")
        with open(summary_file, 'w', encoding='utf-8') as f:
            f.write(f"Website: {site_name}\n")
            f.write(f"Total articles scraped: {len(data)}\n")
            f.write(f"Scraping completed at: {datetime.now()}\n")
            f.write(f"Files created:\n- {json_file}\n- {csv_file}\n")
        
        self.logger.info(f"Saved {len(data)} articles for {site_name}")

    def crawl_caregiver_topics(self) -> Set[str]:
        """
        Crawl Caregiver.com articles page to get all topic URLs (like medication-management, mobility)
        
        Returns:
            Set of topic URLs
        """
        articles_url = self.websites['caregiver']['articles_url']
        self.logger.info(f"Fetching topics from: {articles_url}")
        
        articles_soup = self.get_page_content(articles_url)
        if not articles_soup:
            self.logger.error("Failed to fetch articles page")
            return set()
        
        topic_links = set()
        base_url = self.websites['caregiver']['base_url']
        
        # Find all topic/category links from the articles page
        category_links = articles_soup.select('a[href*="/articles/"]')
        
        for link in category_links:
            href = link.get('href')
            if href:
                full_url = urljoin(base_url, href)
                if '/articles/' in full_url:
                    # Check if this is a topic page (like /articles/medication-management)
                    # Topic pages typically don't end with trailing slash and are not individual articles
                    url_parts = full_url.rstrip('/').split('/')
                    if len(url_parts) == 5 and not full_url.endswith('/'):  # /articles/topic-name format
                        topic_links.add(full_url)
        
        self.logger.info(f"Found {len(topic_links)} topic links from caregiver.com")
        return topic_links

    def crawl_caregiver_topic_articles(self, topic_url: str) -> Set[str]:
        """
        Crawl a specific caregiver topic page to get article links
        
        Args:
            topic_url: URL of the topic page (e.g., /articles/medication-management)
            
        Returns:
            Set of article URLs from this topic
        """
        article_links = set()
        base_url = self.websites['caregiver']['base_url']
        
        self.logger.info(f"Checking caregiver topic page: {topic_url}")
        soup = self.get_page_content(topic_url)
        if soup:
            # Extract article links from this topic page
            # Look for links that end with trailing slash (individual articles)
            all_links = soup.select('a[href*="/articles/"]')
            
            for link in all_links:
                href = link.get('href')
                if href:
                    full_url = urljoin(base_url, href)
                    if '/articles/' in full_url:
                        # Individual articles typically end with trailing slash
                        # e.g., /articles/caregivers_gift/ or /articles/drug-take-back-day/
                        if full_url.endswith('/') and full_url != topic_url:
                            article_links.add(full_url)
            
            # Also look for pagination in topic pages
            pagination_links = soup.select('a[href*="page"]')
            for page_link in pagination_links[:3]:  # Limit pagination pages
                href = page_link.get('href')
                if href:
                    page_url = urljoin(base_url, href)
                    if self.is_valid_article_url(page_url, base_url):
                        page_soup = self.get_page_content(page_url)
                        if page_soup:
                            page_articles = page_soup.select('a[href*="/articles/"]')
                            for article_link in page_articles:
                                article_href = article_link.get('href')
                                if article_href:
                                    article_url = urljoin(base_url, article_href)
                                    if article_url.endswith('/') and '/articles/' in article_url:
                                        article_links.add(article_url)
        
        return article_links

    def crawl_caregiver_articles(self) -> Set[str]:
        """
        Crawl Caregiver.com using the topic-based structure
        
        Returns:
            Set of article URLs
        """
        self.logger.info("Using topic-based crawling for Caregiver.com")
        
        # Get all topic links (like /articles/medication-management)
        topic_links = self.crawl_caregiver_topics()
        
        # Limit number of topics to process
        topic_links = list(topic_links)[:15]  # Process first 15 topics
        
        article_links = set()
        
        # Crawl each topic for articles
        for i, topic_url in enumerate(topic_links, 1):
            self.logger.info(f"Processing caregiver topic {i}/{len(topic_links)}: {topic_url}")
            topic_articles = self.crawl_caregiver_topic_articles(topic_url)
            article_links.update(topic_articles)
            
            # Stop if we have enough articles
            if len(article_links) >= self.max_articles:
                break
        
        self.logger.info(f"Found {len(article_links)} article links from caregiver.com")
        return article_links

    def crawl_agingcare_topics(self) -> Set[str]:
        """
        Crawl AgingCare.com topics page to get all topic URLs
        
        Returns:
            Set of topic URLs
        """
        topics_url = self.websites['agingcare']['topics_url']
        self.logger.info(f"Fetching topics from: {topics_url}")
        
        topics_soup = self.get_page_content(topics_url)
        if not topics_soup:
            self.logger.error("Failed to fetch topics page")
            return set()
        
        topic_links = set()
        
        # Find all topic links
        topic_selectors = self.websites['agingcare']['topic_selectors']
        for selector in topic_selectors:
            links = topics_soup.select(selector)
            for link in links:
                href = link.get('href')
                if href:
                    full_url = urljoin(self.websites['agingcare']['base_url'], href)
                    # Ensure it's a valid topic URL
                    if '/topics/' in full_url and full_url not in topic_links:
                        topic_links.add(full_url)
        
        self.logger.info(f"Found {len(topic_links)} topic links")
        return topic_links

    def crawl_topic_articles(self, topic_url: str) -> Set[str]:
        """
        Crawl a specific topic page to get article links
        
        Args:
            topic_url: URL of the topic page
            
        Returns:
            Set of article URLs from this topic
        """
        article_links = set()
        base_url = self.websites['agingcare']['base_url']
        
        # Try both the topic URL and the /articles version
        urls_to_try = [
            topic_url,
            topic_url.rstrip('/') + '/articles' if not topic_url.endswith('/articles') else topic_url
        ]
        
        for url in urls_to_try:
            self.logger.info(f"Checking topic page: {url}")
            soup = self.get_page_content(url)
            if soup:
                # Extract article links from this topic page
                links = self.extract_article_links(
                    soup, base_url, self.websites['agingcare']['article_selectors']
                )
                article_links.update(links)
                
                # Look for pagination in topic pages
                pagination_links = soup.select('a[href*="page"]')
                for page_link in pagination_links[:3]:  # Limit pagination pages
                    href = page_link.get('href')
                    if href:
                        page_url = urljoin(base_url, href)
                        if self.is_valid_article_url(page_url, base_url):
                            page_soup = self.get_page_content(page_url)
                            if page_soup:
                                more_links = self.extract_article_links(
                                    page_soup, base_url, self.websites['agingcare']['article_selectors']
                                )
                                article_links.update(more_links)
        
        return article_links

    def crawl_website(self, site_name: str):
        """
        Crawl a specific website
        
        Args:
            site_name: Name of the website configuration
        """
        site_config = self.websites[site_name]
        base_url = site_config['base_url']
        
        self.logger.info(f"Starting to crawl {site_name} ({base_url})")
        
        article_links = set()
        
        if site_name == 'agingcare':
            # Special handling for AgingCare.com with topics structure
            self.logger.info("Using topics-based crawling for AgingCare.com")
            
            # Get all topic links
            topic_links = self.crawl_agingcare_topics()
            
            # Limit number of topics to process
            topic_links = list(topic_links)[:20]  # Process first 20 topics
            
            # Crawl each topic for articles
            for i, topic_url in enumerate(topic_links, 1):
                self.logger.info(f"Processing topic {i}/{len(topic_links)}: {topic_url}")
                topic_articles = self.crawl_topic_articles(topic_url)
                article_links.update(topic_articles)
                
                # Stop if we have enough articles
                if len(article_links) >= self.max_articles:
                    break
                    
        elif site_name == 'caregiver':
            # Special handling for Caregiver.com with articles structure
            self.logger.info("Using articles-based crawling for Caregiver.com")
            article_links = self.crawl_caregiver_articles()
            
        else:
            # Standard crawling for other websites
            main_soup = self.get_page_content(base_url)
            if not main_soup:
                self.logger.error(f"Failed to fetch main page for {site_name}")
                return
            
            # Extract article links
            article_links = self.extract_article_links(
                main_soup, base_url, site_config['article_selectors']
            )
            
            # Also try to find pagination or category pages for more articles
            pagination_selectors = [
                'a[href*="page"]', '.pagination a', '.next a',
                'a[href*="category"]', 'a[href*="tag"]'
            ]
            
            for selector in pagination_selectors:
                page_links = main_soup.select(selector)
                for link in page_links[:5]:  # Limit to first 5 pagination pages
                    href = link.get('href')
                    if href:
                        page_url = urljoin(base_url, href)
                        if self.is_valid_article_url(page_url, base_url):
                            page_soup = self.get_page_content(page_url)
                            if page_soup:
                                more_links = self.extract_article_links(
                                    page_soup, base_url, site_config['article_selectors']
                                )
                                article_links.update(more_links)
        
        self.logger.info(f"Found {len(article_links)} article links for {site_name}")
        
        # Limit the number of articles to crawl
        article_links = list(article_links)[:self.max_articles]
        
        # Crawl articles
        articles_data = []
        for i, article_url in enumerate(article_links, 1):
            self.logger.info(f"Crawling article {i}/{len(article_links)}: {article_url}")
            
            article_soup = self.get_page_content(article_url)
            if article_soup:
                article_data = self.extract_article_data(article_soup, article_url)
                if article_data['title'] and article_data['content']:
                    articles_data.append(article_data)
        
        # Save data
        self.save_data(articles_data, site_name)

    def run(self):
        """Run the complete crawling process"""
        self.logger.info("Starting caregiver websites crawling process")
        
        # Create directories
        self.create_directories()
        
        # Crawl each website
        for site_name in self.websites.keys():
            try:
                self.crawl_website(site_name)
            except Exception as e:
                self.logger.error(f"Error crawling {site_name}: {str(e)}")
        
        self.logger.info("Crawling process completed")
        
        # Generate final report
        self.generate_report()

    def generate_report(self):
        """Generate a final crawling report"""
        report_file = os.path.join("data2", "crawling_report.txt")
        
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("CAREGIVER WEBSITES CRAWLING REPORT\n")
            f.write("=" * 40 + "\n\n")
            f.write(f"Crawling completed at: {datetime.now()}\n")
            f.write(f"Total URLs visited: {len(self.visited_urls)}\n\n")
            
            # Count files in each directory
            for site_name in self.websites.keys():
                site_dir = os.path.join("data", site_name)
                if os.path.exists(site_dir):
                    files = os.listdir(site_dir)
                    f.write(f"{site_name.upper()}:\n")
                    f.write(f"  Files created: {len(files)}\n")
                    for file in files:
                        f.write(f"    - {file}\n")
                    f.write("\n")
        
        self.logger.info(f"Final report saved to {report_file}")


if __name__ == "__main__":
    # Configuration
    DELAY_BETWEEN_REQUESTS = 2  # seconds
    MAX_ARTICLES_PER_SITE = 200  # Adjust based on needs
    
    # Initialize and run crawler
    crawler = CaregiverCrawler(
        base_delay=DELAY_BETWEEN_REQUESTS,
        max_articles=MAX_ARTICLES_PER_SITE
    )
    
    crawler.run()