1. asyncio is single threaded and runs on a single process
it uses cooperative multitasking 
2. IO bound and cup bound process

in the asyncio there are three main types of awaitable objects
1. coroutines: created when you create async function
2. tasks: tasks are wrappers around coroutines on the event loop
3. furutes: this are low level objects which are represending eventual resuls 


the task will kepp track of whether the coroutine finished successfully or raised as error
or get cancelled just like a future work
unlike corouting object tasks can be scheduled on the event loop
and just sit there without being run until the loop get control
you can queue out multiple task at once and then the event loop will be able to run them
whenever it is ready