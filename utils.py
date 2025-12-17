import time

def logProcessTime(start:time, process:str):
    duration = time.time() - start
    print(f"Process {process} took {duration:.2f} seconds to run")

def startLogProcess(process:str)->time:
    print(f"Starting process {process}")
    return time.time()

def logRequestIn(process:str, request):
    print("------------------------------------------------------------------------------------------------")
    print(f"Log request of {process}:")
    print(f"{request}")
    print("------------------------------------------------------------------------------------------------")

def logResponseOut(process:str, response):
    print("------------------------------------------------------------------------------------------------")
    print(f"Log response of {process}:")
    print(f"{response}")
    print("------------------------------------------------------------------------------------------------")