import numpy as np

try:
    print("======"+"LOAD THE DATA"+"======")
    data=np.loadtxt("./students.csv",dtype=np.int64,delimiter=",",skiprows=1)
    print("======"+"LOAD THE DATA"+"======")

    print("======"+"INSPECT ARRAY"+"======")
    print("shape:",data.shape)
    print("number of dimensions:",data.ndim)
    print("size:",data.size)
    print("dtype",data.dtype)
    print("======"+"INSPECT ARRAY"+"======")
    
    marks=data[:,1:]
    print("10th row:",data[10])
    print("first 5 rows",data[0:5])
    print("midterm and final marks of last 5 students:",data[-5:,[3,4]])
    print("final marks of every 4th student:",data[::4,4])
    print("rows 11 to 20 with only the quiz and midterm columns",data[10:20,[1,3]])
    print("======"+"INSPECT ARRAY"+"======")
    print("======"+"STATISTICS"+"======")
    print("mean:",marks.mean(axis=1))
    print("median:",np.median(marks,axis=1))
    print("standard deviation:",marks.std(axis=1))
    print("highest:",marks.max(axis=1))
    print("lowest:",marks.min(axis=1))
    print("======"+"STATISTICS"+"======")
    print("======"+"TOTALS AND RESULTS"+"======")
    weights = np.array([0.20, 0.10, 0.30, 0.40])
    totals = np.dot(marks, weights)
    highest = np.max(totals)
    lowest = np.min(totals)
    average = np.mean(totals)
    passed_count = int(np.sum(totals >= 50))
    topper_idx = int(np.argmax(totals))
    topper_id = data[topper_idx,0]

    print("Weighted totals:", np.round(totals, 2))
    print(f"Highest total: {highest:.2f}")
    print(f"Lowest total:  {lowest:.2f}")
    print(f"Average total: {average:.2f}")
    print(f"Passed count:  {passed_count}")
    print(f"Topper ID:     {topper_id} ({totals[topper_idx]:.2f})")
    print("======"+"TOTALS AND RESULTS"+"======")
    print("======"+"RESHAPE, STACK AND SPLIT"+"======")
    reshaped_totals=totals.reshape(-1,1)
    data_with_total=np.hstack((data,reshaped_totals))
    first_half, second_half = np.vsplit(data_with_total, 2)

    # 3. Compare the average total (last column, index -1) of both halves
    avg_first = np.mean(first_half[:, -1])
    avg_second = np.mean(second_half[:, -1])
    diff = avg_second - avg_first

    print("New shape:", data_with_total.shape)
    print(f"First half average total (20 students):  {avg_first:.2f}")
    print(f"Second half average total (20 students): {avg_second:.2f}")
    print(f"Difference (second - first):             {diff:+.2f}")
    print("======"+"RESHAPE, STACK AND SPLIT"+"======")
except Exception as e:
    print(e);