#include <iostream>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <vector>
#include <string>
#include <cmath>
#include <cassert>

using namespace std;

struct OutputMDAV {
  int g;                  // Number of clusters
  vector<int> index;      // index[j] = i => j-th record (1..n) in cluster j (1..g)
  vector<int> nrecords;   // Number of records in each cluster
};


vector<vector<double>> loadCSV(const string &filename) {
    ifstream in(filename);
    string line;
    vector<vector<double>> data;

    // Skip header
    getline(in, line);                

    while (getline(in, line)) {
        stringstream ss(line);
        vector<double> row;
        string cell;
        while (getline(ss, cell, ',')) {
            row.push_back(stod(cell));
        }
        data.push_back(move(row));
    }
    return data;
}

double mean(const vector<double> &v) {
    double sum = 0.0;
    for (double val : v) {
        sum += val;
    }
    return sum / v.size();
}

double stdev(const vector<double> &v, double mean) {
    double sumSq = 0.0;
    for (double val : v) {
        double diff = val - mean;
        sumSq += diff * diff;
    }
    return sqrt(sumSq / v.size());
}

void standarize(vector<vector<double>> &X) {
    int m = X.size();
    int n = X[0].size();

    for (int j = 0; j < n; ++j) {
        vector<double> column(m);
        for (int i = 0; i < m; ++i) {
            column[i] = X[i][j];
        }

        double colMean = mean(column);
        double colStd = stdev(column, colMean);

        for (int i = 0; i < m; ++i) {
            X[i][j] = (X[i][j] - colMean) / colStd;
        }
    }
}

double d(const vector<double> &a, const vector<double> &b) {
  double dist = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    double diff = a[i] - b[i];
    dist += diff * diff;
  }
  return dist;
}

vector<double> findCentroid(const vector<vector<double>>& points, const vector<int>& index) {
    int m = points.size();
    int n = points[0].size();
    vector<double> centroid(n, 0.0);
    int count = 0;

    for (int i = 0; i < m; ++i) {
        if (index[i] != -1) continue; // skip assigned points
        for (int j = 0; j < n; ++j) {
            centroid[j] += points[i][j];
        }
        count++;
    }

    if (count == 0) return centroid; // avoid division by zero
    for (int j = 0; j < n; ++j) {
        centroid[j] /= count;
    }

    return centroid;
}

int findFurthest(const vector<vector<double>>& X, const vector<double>& point, const vector<int>& index) {
    double maxDist = -1.0;
    int maxDistIdx = -1;

    for (int i = 0; i < X.size(); ++i) {
        if (index[i] != -1) continue; // skip assigned points

        double dist = d(X[i], point);
        if (dist > maxDist) {
            maxDist = dist;
            maxDistIdx = i;
        }
    }

    return maxDistIdx;
}

vector<int> KNN(const vector<vector<double>>& X, const vector<double>& c, const int& k, const vector<int>& index) {
    vector<pair<double, int>> distances(X.size());

    for (int i = 0; i < (int)X.size(); ++i) {
      if (index[i] == -1) {
          distances[i] = { d(X[i], c), i };
      }
    }

    sort(distances.begin(), distances.end());
    vector<int> knnIndices(k);
    for (int i = 0; i < k; ++i)
        knnIndices[i] = distances[i].second;

    return knnIndices;
}

void assignCluster(vector<int>& index, vector<int>& nrecords, const vector<int>& knnIndices) {
  int g = nrecords.size()+1;
  for (int idx : knnIndices) index[idx] = g;
  nrecords.push_back(knnIndices.size());
}

OutputMDAV MDAV(const vector<vector<double>> &X, const int &k) {
  vector<int> index(X.size(), -1);
  vector<int> nrecords;
  int remaining = X.size();

  while (remaining > 0) {

    // Case 1: remaining >= 3k
    if (remaining >= 3 * k) {
      vector<double> meanX = findCentroid(X, index);
      int xr = findFurthest(X, meanX, index);
      int xs = findFurthest(X, X[xr], index);

      vector<int> knn_r = KNN(X, X[xr], k-1, index);
      knn_r.push_back(xr);
      assignCluster(index, nrecords, knn_r);

      vector<int> knn_s = KNN(X, X[xs], k-1, index);
      knn_s.push_back(xs);
      assignCluster(index, nrecords, knn_s);

      remaining = count(index.begin(), index.end(), -1);
    }

    // Case 2: 2k <= remaining < 3k-1
    else if (remaining >= 2 * k) {
      vector<double> meanX = findCentroid(X, index);
      int xr = findFurthest(X, meanX, index);

      vector<int> knn_r = KNN(X, X[xr], k-1, index);
      knn_r.push_back(xr);
      assignCluster(index, nrecords, knn_r);

      vector<int> knn_s;
      for (int i = 0; i < X.size(); ++i)
          if (index[i] == -1) knn_s.push_back(i);
      assignCluster(index, nrecords, knn_s);

      break;
    }

    // Case 3: remaining < 2k
    else {
      vector<int> cluster;
      for (int i = 0; i < X.size(); ++i)
          if (index[i] == -1) cluster.push_back(i);
      assignCluster(index, nrecords, cluster);

      break;
    }
  }
  return { (int)nrecords.size(), index, nrecords };
}

double SST(const vector<vector<double>> &X) {
  vector<int> index(X.size(), -1);
  vector<double> centroid = findCentroid(X, index);
  double sst = 0.0;

  for (int i = 0; i < X.size(); ++i) {
    sst += d(X[i], centroid);
  }
  return sst;
}

double SSE(const vector<vector<double>> &X, const OutputMDAV &output) {
  double sse = 0.0;
  int g = output.g;
  vector<int> index = output.index;

  for (int c=1; c <= g; ++c) {
    vector<int> clusterIndices;
    for (int i = 0; i < index.size(); ++i) {
      if (index[i] == c) {
        clusterIndices.push_back(i);
      }
    }

    // Create mask for current cluster to find the centroid
    vector<int> clusterMask(X.size(), 0);
    for (int idx : clusterIndices) clusterMask[idx] = -1;

    vector<double> centroid = findCentroid(X, clusterMask);

    for (int idx : clusterIndices) {
      sse += d(X[idx], centroid);
    }
  }
  return sse;
}


int main(int argc, char* argv[])
{
  vector<vector<double>> X;
  int k = stoi(argv[1]);

  X = loadCSV("Tarragona.txt");
  standarize(X);
  OutputMDAV result = MDAV(X, k);

  // Display results
  cout << "Number of clusters: " << result.g << endl;

  for (int i = 0; i < result.g; ++i) {
    cout << "Cluster " << (i + 1) << ": " << result.nrecords[i] << " records" << endl;
  }

  for (int i = 0; i < X.size(); ++i) {
    cout << "Record " << (i + 1) << " assigned to cluster " << result.index[i] << endl;
  }

  double sst = SST(X);
  double sse = SSE(X, result);
  
  cout << "SST: " << sst << endl;
  cout << "SSE: " << sse << endl;
  cout << "L: " << sse / sst << endl;


  return 0;
}