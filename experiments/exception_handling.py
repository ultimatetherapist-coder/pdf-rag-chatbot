try:
    num1 = int(input("Enter number 1: "))
    num2 = int(input("Enter number 2: "))
    print(num1 / num2)

except ZeroDivisionError:
    print("Num2 cannot be zero.")

except ValueError:
    print("Pls enter valid vvalue of num2")

finally:
    print("Program Completed")