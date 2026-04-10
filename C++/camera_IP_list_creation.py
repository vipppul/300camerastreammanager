import json

def format_camera_list(ip_addresses):
    cameras = []
    
    # enumerate provides both the index (for camera_id) and the ip
    for index, ip in enumerate(ip_addresses):
        camera_data = {
            "camera_id": index,
            "rtsp_url": f"rtsp://admin:abcd1234@{ip}:554/Streaming/Channels/1"
        }
        cameras.append(camera_data)
        
    return {"cameras": cameras}

# --- Example Usage ---

# Your list of IP addresses
my_ips =[
    "10.10.3.102", "10.10.3.103", "10.10.3.108", "10.10.3.106", "10.10.3.101",
    "10.10.3.107", "10.10.3.90",  "10.10.3.105", "10.10.3.76",  "10.10.3.86",
    "10.10.3.96",  "10.10.3.87",  "10.10.3.83",  "10.10.3.91",  "10.10.3.85",
    "10.10.3.82",  "10.10.3.93",  "10.10.3.18",  "10.10.3.84",  "10.10.3.94",
    "10.10.3.80",  "10.10.3.79",  "10.10.3.98",  "10.10.3.99",  "10.10.3.77",
    "10.10.3.88",  "10.10.3.89",

    "10.10.3.30", "10.10.3.109", "10.10.3.29", "10.10.3.129", "10.10.3.112",
    "10.10.3.116", "10.10.3.115", "10.10.3.114", "10.10.3.111", "10.10.3.7",
    "10.10.3.113", "10.10.3.20", "10.10.3.10", "10.10.3.26", "10.10.3.25",
    "10.10.3.110", "10.10.3.22", "10.10.3.28", "10.10.3.117", "10.10.3.5",

    "10.10.3.9", "10.10.3.16", "10.10.3.19", "10.10.3.35", "10.10.3.21",
    "10.10.3.15", "10.10.3.2", "10.10.3.27", "10.10.3.4", "10.10.3.130",
    "10.10.3.17", "10.10.3.252"
    
]

# Generate the formatted dictionary
formatted_data = format_camera_list(my_ips)

# Print the result nicely formatted as JSON
print(json.dumps(formatted_data, indent=4))