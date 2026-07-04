from langchain_community.document_loaders import WebBaseLoader

loader = WebBaseLoader("https://www.flipkart.com/ambrane-10000-mah-22-5-w-wireless-magsafe-compact-pocket-size-power-bank/p/itmcfbef08c95b54?pid=PWBH2Y8YJYGPZFET&lid=LSTPWBH2Y8YJYGPZFET4EZSUL&marketplace=FLIPKART&store=tyy%2F4mr%2Ffu6&srno=b_1_1&otracker=browse&fm=organic&iid=en_9U2sQtcjDL504lXwgadVXFV0LWY4ajV09nME00iLGr89KmxL9Px956mPlYEboe-9z2LJBm9xZliKgP252iNb_icO8vivHU8_GIbHveta7BeEUEcuYJMsoeq-Z6eEu9pf&ppt=None&ppn=None&ssid=3qwyhm9hq80000001783125970769&ov_redirect=true&ov_redirect=true")

documents = loader.load()

print(len(documents))
print(documents[0].page_content)