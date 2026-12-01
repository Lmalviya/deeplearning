
import asyncio
import time

def sync_function(test_param: str) -> str:
    print("This is syncronous function")

    time.sleep(1)
    return f"Sync Result: {test_param}"


async def async_function(test_param: str) -> str:
    print("This is asyncronous function")

    await asyncio.sleep(3)

    return f"Aync Result: {test_param}"

async def main():
    # sync_result = sync_function("Test sync")
    # print(f"Function Result: {sync_result}")

    # ----

    # coroutine_obj = async_function("Test2")
    # print(coroutine_obj)

    # async_result = await coroutine_obj
    # print(async_result)

    # ------

    # task = asyncio.create_task(async_function("Test 3"))
    # print(task)

    # task_result = await task
    # print(task_result)

    # ---

    task1 = asyncio.create_task(async_function("Test 1"))
    task2 = asyncio.create_task(async_function("Test 2"))
    result1 = await task1
    print("task 1 successfully completed")
    result2 = await task2
    print("task 2 is successfully completed")

    return [result1, result2]


if __name__ == "__main__":
    t1 = time.perf_counter()
    asyncio.run(main())
    t2 = time.perf_counter()
    print(f"Total Execution Time: {t2-t1:.2f}")