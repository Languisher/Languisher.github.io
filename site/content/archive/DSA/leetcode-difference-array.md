---
url: /blog/dsa/leetcode-difference-array/
title: Difference Arrays for Range Updates
content_lang: en
date: '2026-04-23T20:07:36.763Z'
author: Nan Lin
draft: false
tags:
- Data Structures
categories:
- data-structures-and-algorithms
- cs-basics
show_toc: true
aliases:
- /posts/leetcode-difference-array/
- /en/posts/leetcode-difference-array/
abbrlink: leetcode-difference-array
description: A difference array records where a value changes.
---

A difference array records where a value changes. For an array $a$, set $d_0=a_0$ and $d_i=a_i-a_{i-1}$ for $i>0$. A prefix sum of $d$ reconstructs $a$.

![Adjacent differences encode the original sequence.](/media/posts/DSA/Attachments/diff_array.png)

## Update only the boundaries

Adding $x$ on $[l,r)$ changes $d_l$ by $+x$ and $d_r$ by $-x$. Skip the second write when $r=n$, or allocate an extra sentinel. Interior differences stay unchanged because both operands increase by $x$.

![A positive change starts the interval and a negative one ends it.](/media/posts/DSA/Attachments/difference_array.png)

For $m$ updates on $n$ entries, the total work is $O(n+m)$ including reconstruction. Each update takes $O(1)$, but reading all current values still requires a scan.

## Flight bookings

Flight numbers start at one and both endpoints are included. A booking from flight 2 through 4 becomes the zero-based interval $[1,4)$. Each example below is a separate C++ submission using `std::vector`.

```cpp
class Solution {
public:
    vector<int> corpFlightBookings(vector<vector<int>>& bookings, int n) {
        BookingsData bookings_data = BookingsData(n);
        bookings_data.insert(bookings);
        return bookings_data.getData();
    }

private:
    class BookingsData {
    private:
        vector<int> diff;
    public:
        BookingsData(int n)
            : diff(n) {}

        void insert(vector<vector<int>>& bookings) {
            for (auto& booking: bookings) {
                insert_once(booking);
            }
        }

        void insert_once(vector<int>& booking) {
            int start = booking[0];
            int end = booking[1];
            int num = booking[2];

            diff[start-1] += num; // correspond to input
            if (end != diff.size()) diff[end] -= num; // correspond to input
        }

        vector<int> getData() {
            vector<int> data(diff.size());
            if (!data.empty()) data[0] = diff[0];
            for (int i=1; i<diff.size(); i++) {
                data[i] = data[i-1] + diff[i];
            }

            return data;
        }
    };
};
```

## Car pooling

Passengers leave at the destination, so a trip occupies $[from,to)$. Combine changes at the same stop before testing capacity. A drop-off and pickup at the same location can use the same seat.

```cpp
class Solution {
public:
    bool carPooling(vector<vector<int>>& trips, int capacity) {
        NumPassengersArr num_passengers_arr = NumPassengersArr();
        num_passengers_arr.update(trips);
        return num_passengers_arr.isInCapacity(capacity);
    }
private:
    class NumPassengersArr {
    private:
        static constexpr int MAX_TRIP_LENGTH = 1000;
        vector<int> diff;
    public:
        NumPassengersArr()
            : diff(MAX_TRIP_LENGTH + 1) {}

        void update_one_trip(vector<int>& trip) {
            int numPassengers = trip[0];
            int from_pos = trip[1];
            int to_pos = trip[2];

            diff[from_pos] += numPassengers;
            diff[to_pos] -= numPassengers; // The trip excludes this stop.
        }

        void update(vector<vector<int>>& trips) {
            for (auto& trip: trips) {
                update_one_trip(trip);
            }
        }

        bool isInCapacity(int capacity) {
            int num_passengers = 0;
            for (int i=0; i<=MAX_TRIP_LENGTH; i++) {
                num_passengers += diff[i];
                if (num_passengers > capacity) return false;
            }
            return true;
        }
    };
};
```

For sparse coordinates, sort the change points and scan them in order. A dense array works here because the problem bounds the stops at 1000.

## Related reading

- [LeetCode 1109](https://leetcode.cn/problems/corporate-flight-bookings/description/) (in Chinese)
- [LeetCode 1094](https://leetcode.cn/problems/car-pooling/description/) (in Chinese)
